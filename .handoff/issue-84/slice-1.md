# #84 slice 1: bounded section-scoped continuity investigation

Repo fvanevski/nemovox, branch issue/84, governing #84/#80 and AGENTS.md. Accepted base 70e8387c740d637087a8520e2104c2af38210986, tree 658e2397d9a61be8e60013967402288d30fcbd41. EXEC/TREE/INSTR_BLOB from kickoff. Follow docs/ISSUE_84_SCOPE_QUALIFICATION.md; never feed rubric to inference. Isolated diagnostic, not production qualification. Operator handing this contract authorizes every declared reversible step, bounded native execution, scoped integration repair and evidence publication. No repetitive confirmation. Separate gates for editorial change, production integration/promotion, merge/deploy/close. No new PR by agent.
LOCAL_AGENT_PRIMARY=build (task intent)
LOCAL_AGENT_HARNESS=codex (Antigravity interchangeable)
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
REMOTE_UPDATE=allowed
SOURCE_REMOTE_UPDATE=allowed
EVIDENCE_REMOTE_UPDATE=allowed
EVIDENCE_ROOT=.handoff/issue-84/evidence/slice-1
EVIDENCE_PACKET_REQUIRED=yes
EVIDENCE_ARCHIVE_REQUIRED=yes
PRIVATE_ARCHIVE_UPLOAD_REQUIRED=yes
CENTRAL_REVIEW_ATTACHMENT_REQUIRED=yes
REPOSITORY_VERIFY_AUTHORITY=trusted-actions-if-admissible-otherwise-local-fallback
INDEPENDENT_PR_REVIEW=central-owned
LIVE_DATASTORE_CORROBORATION=not-applicable

Use admitted remote reasoning harness. Current Codex raw RTK route from first command: rtk proxy bash -ec '<literal command block>' if hook requires it; native equivalent if actually permitted, one harmless discovery if unknown. No hook bypass. Native Git/source first, Serena for unresolved symbols/references, GitNexus fresh index for distinct call/impact question, raw Probe only distinct retrieval gap; OpenViking historical not authority. No Probe Agent or plugin changes. Preserve exact raw evidence.

## T1 exact admission and isolated setup
Verify launch workdir /workspace/nvidia-transcribe and origin repo identity without credentials. Agent Bash set -euo pipefail, umask 077, use kickoff values; rebind paths on each fresh invocation or use verified private binding file.

    OWNER=/workspace/nvidia-transcribe
    BASE=70e8387c740d637087a8520e2104c2af38210986
    BASE_TREE=658e2397d9a61be8e60013967402288d30fcbd41
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    test "$(git -C "$OWNER" rev-parse --show-toplevel)" = "$OWNER"
    git -C "$OWNER" fetch origin refs/heads/issue/84
    test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$EXEC"
    test "$(git -C "$OWNER" cat-file -t "$EXEC")" = commit
    test "$(git -C "$OWNER" rev-parse "$EXEC^{tree}")" = "$TREE"
    test "$(git -C "$OWNER" rev-parse "$EXEC:.handoff/issue-84/slice-1.md")" = "$INSTR_BLOB"
    git -C "$OWNER" fetch origin refs/heads/main
    test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$BASE"
    test "$(git -C "$OWNER" rev-parse "$BASE^{tree}")" = "$BASE_TREE"
    SCRATCH=$(mktemp -d /tmp/nemovox-issue84-s1-XXXXXXXX)
    WT="$SCRATCH/candidate"
    PRIVATE="$SCRATCH/private"
    PUBLIC="$SCRATCH/public"
    mkdir "$PRIVATE" "$PUBLIC" "$PRIVATE/identity" "$PRIVATE/checks"
    git -C "$OWNER" status --porcelain=v1 --untracked-files=all > "$PRIVATE/identity/owner-before.status"
    git -C "$OWNER" rev-parse HEAD > "$PRIVATE/identity/owner-before.head"
    git -C "$OWNER" worktree add --detach "$WT" "$EXEC"
    test "$(git -C "$WT" rev-parse HEAD)" = "$EXEC"
    test -z "$(git -C "$WT" status --porcelain=v1 --untracked-files=all)"
    test -x "$PY" && test -x "$STUDIO_PY"
    git -C "$WT" diff --name-status "$BASE" "$EXEC" > "$PRIVATE/identity/paths.txt"
    git -C "$WT" diff --binary "$BASE" "$EXEC" > "$PRIVATE/identity/candidate.patch"
    git -C "$WT" rev-parse HEAD HEAD^{tree} > "$PRIVATE/identity/candidate.git"

Record actual interpreter paths/versions/hashes, harness, owner before/after, unchanged web tree/pyproject/workflow proof for Central reuse. No arbitrary .env for CPU; if needed source first then reassert handoff-owned paths/PYTHONPATH. No config/credential dump or owner checkout mutations. Done: exact candidate, source/base/tree/blob and clean worktree.

## T2 deterministic checks and freeze
Run from WT with exact interpreters and private receipts. Bind variables every invocation.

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
    runcheck primary-import "$PY" -c 'from pathlib import Path; import nvidia_transcribe.recording_context as r; import scripts.issue84_scope as q; import scripts.qualify_issue84_scope as d; root=Path.cwd(); assert Path(r.__file__).resolve().is_relative_to(root/"src"); assert Path(q.__file__).resolve().is_relative_to(root/"scripts"); assert Path(d.__file__).resolve().is_relative_to(root/"scripts")' || :
    runcheck studio-import "$STUDIO_PY" -c 'from pathlib import Path; import nvidia_transcribe.recording_context as r; import scripts.issue84_scope as q; root=Path.cwd(); assert Path(r.__file__).resolve().is_relative_to(root/"src"); assert Path(q.__file__).resolve().is_relative_to(root/"scripts")' || :
    runcheck whitespace git diff --check "$BASE"...HEAD || :
    runcheck compile "$PY" -m compileall -q src scripts tests || :
    runcheck focused "$PY" -m pytest -q tests/test_issue84_scope.py tests/test_narrative_context.py tests/test_recording_review.py tests/test_translation_review.py tests/test_source_recovery.py tests/test_connected_units.py tests/test_practical_context.py || :
    runcheck studio "$STUDIO_PY" -m pytest -q tests/test_studio_api.py tests/test_studio_export_api.py tests/test_studio_exports.py || :
    runcheck plan "$PY" -m scripts.qualify_issue84_scope check --root "$WT" --commit "$EXEC" --output "$PRIVATE/plan.json" || :

Central owns trusted Actions. If no equivalent exact-head success in kickoff run unchanged authority local fallback:

    runcheck primary-full "$PY" -m pytest -m "not gpu" -ra || :
    runcheck studio-full "$STUDIO_PY" -m pytest -m "not gpu" -ra || :

Inspect actual exits/logs, no count target or hidden skips. Build may fix routine execution/path/env/config/install/permission issues within isolated execution and unambiguous staged implementation/static errors. No new dependencies/versions, registry/model config or services, semantic/schema/algorithm/fixture/rubric/expected result changes, weakened validation. At most one consolidated non-force repair commit limited to three staged script/test files, complete diff and RED/GREEN; recheck exact remote parent before push, read back, rebind EXEC/TREE and rerun affected/full required gates and freeze under separate private path before score. Never change rubric/instruction blob. No post-score model rerun for source repair. Escalate semantic/uncertain, continue safe independent lines. Done: gates and exact frozen plan or typed blocker.

## T3 retained admission (before scored output)
Reuse prior #81–83 accepted findings, not reruns. Existing #82 selected originals archive 9f53f41a8b861176bcc764af9f93638671dd427a128ba35ffe5949df02957740, manifest b7118c53a4304a081cb559b09e3f4359efb77b0e58ab94d34fcec8fa7e7435fa (492 payloads); paired audit de5742707f60e728b89739dc918b79bde0a3b6807f7f339c2595f96145202a62, manifest b82a0c8336a533950981045c804469ed001ad44e566db1db98838b423741c9e9 (11); #83 s2 a5a5f9f7cb37d425cdc9de485e019645d5aa2c88adf5888a5d1603c383165e36 / afdc31ab7f4caa8a01b038294b0aa11fcf218b9a29aa25d5fb04c6628d898b07 (2448). Retrieve only existing relevant selected original checkpoint/request, paired audit and selected physical lineage records; verify retained member digest and accepted original archive/manifest chain, no need duplicate reauth of whole #81 history. Bounded lookup only known prior campaign roots/receipts, no broad /tmp search. Preserve actual source observations, request/owner/section evidence, literal vs derived advice, source-relative references privately, not inferred answers. If missing mark explicit. No live exposed arm until Central authenticates actual section/association inputs; exposed cases are development diagnostics.
Check only genuinely new retained natural inputs since #83 in known repo-owned output/handback roots or operator-supplied existing artifacts, at most two distinct original parent recording IDs <=2000 occurrences each. Exclude all previously exposed parents/derivatives using authenticated inventory. Need actual contract/config, positive continuity or adverse/ambiguous section observations, and independent source-relative evidence. Same-model repeats/shot presence are not identity proof. If none, BLOCKED_NATURAL with bounded search/missingness; if plausible return exact selected originals/observations/reference/independence bytes and hashes for Central natural plan. No local design of truth/association/scoring, acquisition, inference, or answer leakage. Record private identity/retained-admission.json and identity/natural-admission.json with state, identities, selected hashes, exclusions, missingness. Continue independent work even if unavailable. This is a real evidence-dependent design boundary, not generic rediscovery.

## T4 one owned native diagnostic, read-only replay
After T1/T2 pass and T3 frozen admissions. Use current registry, resolve relative path against OWNER; no config changes, downloads, CPU substitution or external service eviction. Read-only GPU before/after. Current admitted resource fingerprint must match prior native identity; if not BLOCKED_NATIVE, no replacement. No local reasoning GPU contention.

    cd "$WT"
    export PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1
    REGISTRY=$(printenv NEMOVOX_MODEL_RESOURCES || :)
    if test -z "$REGISTRY"; then REGISTRY="$OWNER/configs/model-resources.local.json"; fi
    case "$REGISTRY" in /*) ;; *) REGISTRY="$OWNER/$REGISTRY";; esac
    REGISTRY=$(realpath -e "$REGISTRY")
    test -f "$REGISTRY"
    runcheck gpu-before nvidia-smi || :
    runcheck live "$PY" -m scripts.qualify_issue84_scope run --root "$WT" --commit "$EXEC" --registry "$REGISTRY" --output "$PRIVATE/native" --confirm-live || :
    runcheck gpu-after nvidia-smi || :

One fresh output leaf, native journal, max 27 attempts, 4096 output, 2048 thinking, 180s timeout, 180000 work tokens, 900s native, 1200s elapsed, no retry. Actual distinct requests from freeze. Unknown/interrupted stop dispatch and preserve, never replay live. For completed campaign compare admission and preflight exact source/plan hash. Freeze native tree including hidden journal before replay via NUL-safe scoped inventory/hashes; verify no changes afterward.

    runcheck replay "$PY" -m scripts.qualify_issue84_scope replay --root "$WT" --commit "$EXEC" --output "$PRIVATE/native" || :

Replay never dispatches/acquires; read actual exit, results/digest, attempts and costs/owned lifecycle, actual distinct/equal request semantics, invalids/unknowns. No local semantic PASS or avoided vision calls. Done: frozen diagnostic evidence with release and zero-call replay or explicit native failure/blocker.

## T5 seal, publish and hand back
Evidence matrix (R required, S supporting):
- R A1 identity/candidate.git, paths/patch, import/compile/focused/Studio/full or trusted exact-head receipt, actual logs/exits; T1/T2 exact source/tree; unchanged production, public aggregate and private originals.
- R A2 mechanism: plan.json, native admission/plan/intents/terminals/results/summary, source/target/projections, unique native receipt/identical request join; T4 exact distinct inputs, independent Central semantic adjudication pending, private.
- R A2 exposed/natural: identity/retained-admission.json, natural-admission.json, selected originals with source/receipt/member/independence hashes or explicit missingness; T3 original identities, private. No natural/production PASS.
- R A3 cost/ownership/replay: native cost/lifecycle, GPU before/after, replay and native tree hashes; T4 exact receipts, actual settled/unknown/release, private original and screened aggregate. Editorial unchanged, no CLI/Studio delivery claim.
- R publication integrity and complete handback; S nonsecret host versions. No private media, weights, configs, secrets, raw service logs/dialogue/refs or reversible encodings in GitHub.

Write private friction.yaml and criterion map. Curated private archive under SCRATCH outside PRIVATE, mode 0600; use stdlib tarfile/hashlib/json, manifest.json maps each regular normalized relative payload path, bytes, SHA256, criterion, execution identity; no self hash, no symlink/special/absolute/traversal/duplicates. Reopen verify exact inventory and every hash/byte count. Return archive external hash/bytes, manifest hash/count. Keep partials on failure. Exclude raw credentials, config, full media, weights, venv, unrelated data. Operator attaches private archive to Central; do not publish private evidence. Seal before carrier, separate postseal receipt.
Public packet exactly summary.json, checks.json, friction.yaml, manifest.json under .handoff/issue-84/evidence/slice-1. Allowlist aggregate criterion states/counts, source/base/tree, plan digest, actual costs/settled/invalid/unknown, exposed/natural states, replay/release, archive digest/bytes/manifest/count/limitations; checks actual exits/counts/safe hashes. No private paths, case IDs, dialogue/reasons, raw logs, config or refs. Manifest hashes other three. Inspect every member, stage only four paths; check complete staged diff. Verify exact current parent using git ls-remote --refs origin refs/heads/issue/84 (capture successful exit); one non-force evidence-only commit. Immediately before push recheck remote expected parent; git push origin HEAD:refs/heads/issue/84; git fetch origin refs/heads/issue/84; verify FETCH_HEAD, direct parent EXEC, carrier tree and four-path delta and file/blob hashes. Ambiguous write read durable ref before retry, no force/rebase/reset. Main and owner status/head unchanged; final main exact BASE. On movement STALE retain evidence. No PR, merge, deploy, close, activation or historical branch mutation, no recursive cleanup. Preserve scratch. 
Terminal DIAGNOSTIC_COMPLETE (Central semantic pending), PARTIAL_BLOCKED_NATURAL/EXPOSED/NATIVE where missing, FAIL structural/required receipt/ownership/cost violation, STALE source movement. Negative hypothesis distinct from execution failure. Return actual harness/role/workdir, exact base/executed/carrier SHA/tree, per criterion PASS/FAIL/BLOCKED and scope, test exits/counts, plan/physical/logical counts/actual costs, release/replay, all deviations/diffs, blockers and mutation flags. Conversation plus GITHUB_EVIDENCE_ROOT, GITHUB_EVIDENCE_COMMIT, TESTED_SOURCE_SHA, EVIDENCE_REQUIRED_ARTIFACTS, EVIDENCE_INCLUDED_ARTIFACTS, EVIDENCE_MISSING_ARTIFACTS, EVIDENCE_PRIVACY_CHECK, EVIDENCE_INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED, PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE, PRIVATE_ARCHIVE_UPLOAD_REQUIRED, CENTRAL_REVIEW_ATTACHMENT_REQUIRED, EVIDENCE_ARCHIVE_STATUS, EVIDENCE_ARCHIVE_PATH, EVIDENCE_ARCHIVE_SHA256, EVIDENCE_ARCHIVE_BYTES, EVIDENCE_MANIFEST, manifest SHA/count. Central owns acceptance. Stop at handback.

Canonical friction (material recovered events and annotations separately from substantive result):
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
Empty unredacted:
    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"

Escalate semantic/design/API/schema/expected result change, weakened tests/safety, source authority conflict/moved branch, out-of-scope or irreversible mutation or credential exposure. Stop affected line, continue independent safe work. Operator handing contract authorizes declared work; no repeated confirmation.

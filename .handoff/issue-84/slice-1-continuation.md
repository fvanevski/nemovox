# #84 slice 1 continuation — resolve the Central whitespace defect and execute the frozen diagnostic

This is a continuation of the same slice, not a new experimental design or implementation slice. Repository fvanevski/nemovox, issue #84 under #80, branch issue/84; no PR. AGENTS.md, the corrected slice-1.md and unchanged docs/ISSUE_84_SCOPE_QUALIFICATION.md govern except where this narrower continuation explicitly supersedes completed tasks. EXEC/TREE/INSTR_BLOB are supplied in the authenticated kickoff. The operator handing you this contract authorizes all declared reversible operations, without further confirmation.

## Central adjudication and evidence reuse

Accepted main 70e8387c740d637087a8520e2104c2af38210986, tree 658e2397d9a61be8e60013967402288d30fcbd41. Original executed source 15c274b8b4f1dd231bed7567e29b6e3892d61c40, tree 5e02a97eb9a67d09dff2ef0890c11f5a2d3fbaa2. Original evidence carrier ade4143415e189da5496b2ee63b76d758a610ef9, tree 33f9730d7dbe332aa1471369363db132db0c4e37, verified direct child and exact four-file evidence delta.

Central independently authenticated the private archive (5304337 bytes, SHA256 20ff86fdf6a2a6cedbcec909692ec66b726cc248b8d815a01940384078867cff; manifest SHA256 3675bea97dbb891c007c8483227efdfce6139a03c8529ab8546e5f434fbcfffb; 109 payloads, 110 total regular members). All original member sizes/hashes and inventory verified. Original primary focused 339, Studio focused 96, primary and Studio full each 1048 passed; no failures/skips in those suites. Exact import, compile and offline freeze pass. Whitespace failed exit 2 because Central added one trailing space on slice-1.md line 118, outside local repair authority. Central independently reconstructed all five original additions from the archive patch, verified every original blob, reproduced the whitespace finding, removed the single trailing byte and ran git diff --cached --check (exit 0) over those reconstructed additions. Corrected original instruction blob expected 0eb565ac812585ce33c707f908fc3a7e09bea0a9. This is not a complete candidate checkout or fresh final-head verification. No code, tests, model, config, rubric, plan, validation or production change.

Retained evidence: all 58 selected originals joined against three authenticated manifest digests; 15 original-member joins and 21 frozen physical-input joins independently checked. 30 batch and 84 request records across two retained review checkpoints have matching canonical digests. Retained paired diagnoses include promo contamination, title/term drift, vocative and cross-scene inference concerns; no independently established full section/association or speaker map. Source-quality explicitly disclaims verified speaker identity. Exposed data accepted as development evidence, not a scored causal effect; BLOCKED_EXPOSED for actual positively established propagation qualification. Natural bounded search accepted; 11 excluded parent identities in the retained receipt, zero new independent parents. BLOCKED_NATURAL remains; no repeated search, archive assembly, reauthentication campaign, new natural acquisition or exposed model work. Central already has private originals. No independent natural qualification, public delivery qualification or promotion claim.

Freeze canonical semantic SHA256 aef7b00f5c7dd31c92435f4dcec057afdf11d21bdd642ae3bd1e8ddf83d035db. Original plan file SHA256 c9d2cef6df25502da494b97c8203682735b5608722f72f14b778e033df5bb294. Central recomputed all 27 request digests; 18 distinct requests, nine exact reuses. Localized/scoped distinct/equal 5/4, scoped/unscoped 4/5, localized/unscoped 9/0. No native call, intent, terminal or owned acquisition occurred. Native runtime, actual cost/release/replay outstanding. Mechanism inconclusive (unexecuted), implementation research-only, direction continue original experiment. Do not reopen #81-83 or change original criteria.

Friction adjudication: initial commands rejected before execution for missing mandatory RTK prefix, subsequently recovered via admitted raw proxy. Not a product failure or new guard drift; known GHDEV-10 RP-01 route and GHDEV-08 already cover it. Previous conditional initial route was insufficiently explicit; first command below MUST use rtk proxy in Codex, including reads. No speculative native probes or bypass; ordinary permitted alternate harness may use its actual admitted native route. Canonical ledger complete for reported event, preserve COMMANDS_MATCH_HANDOFF=no as original deviation. FRICTION_REVIEW_DISPOSITION=NO_KB_CHANGE, correct invocation and Central whitespace preflight. Original evidence remains immutable.

## Authority

LOCAL_AGENT_PRIMARY=build
LOCAL_AGENT_HARNESS=codex
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
REMOTE_UPDATE=allowed
SOURCE_REMOTE_UPDATE=allowed
EVIDENCE_REMOTE_UPDATE=allowed
EVIDENCE_ROOT=.handoff/issue-84/evidence/slice-1-continuation
EVIDENCE_PACKET_REQUIRED=yes
EVIDENCE_ARCHIVE_REQUIRED=yes
PRIVATE_ARCHIVE_UPLOAD_REQUIRED=yes
CENTRAL_REVIEW_ATTACHMENT_REQUIRED=yes
REPOSITORY_VERIFY_AUTHORITY=local-fallback
INDEPENDENT_PR_REVIEW=central-owned
LIVE_DATASTORE_CORROBORATION=not-applicable

Central owns substantive implementation and acceptance. Standing Codex/Antigravity interchangeability applies. Use remote reasoning model, no local GPU contention, no plugin/config modifications. Codex first shell invocation and every subsequent raw shell command use rtk proxy; use rtk proxy git/cat for individual admission reads or rtk proxy bash -ec '<literal command block>' for multi-step commands. No bare shell probes. Use native Git/source for known paths, Serena/GitNexus/Probe only for distinct unresolved dependency questions, no nested agent or historical memory override.

## T1 — exact corrected source and retained evidence admission

Verify /workspace/nvidia-transcribe owner root/origin identity without credential disclosure. In each new Bash invocation bind variables from kickoff, set -euo pipefail, umask 077; persist only safe private binding file if needed. Do not modify owner checkout. Use exact remote selectors, no tags/prune. From admitted raw proxy:

    OWNER=/workspace/nvidia-transcribe
    BASE=70e8387c740d637087a8520e2104c2af38210986
    OLD=15c274b8b4f1dd231bed7567e29b6e3892d61c40
    CARRIER=ade4143415e189da5496b2ee63b76d758a610ef9
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    test "$(git -C "$OWNER" rev-parse --show-toplevel)" = "$OWNER"
    git -C "$OWNER" fetch --no-tags --no-prune origin refs/heads/issue/84
    test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$EXEC"
    test "$(git -C "$OWNER" cat-file -t "$EXEC")" = commit
    test "$(git -C "$OWNER" rev-parse "$EXEC^{tree}")" = "$TREE"
    test "$(git -C "$OWNER" rev-parse "$EXEC^")" = "$CARRIER"
    test "$(git -C "$OWNER" rev-parse "$EXEC:.handoff/issue-84/slice-1-continuation.md")" = "$INSTR_BLOB"
    test "$(git -C "$OWNER" rev-parse "$EXEC:.handoff/issue-84/slice-1.md")" = 0eb565ac812585ce33c707f908fc3a7e09bea0a9
    test "$(git -C "$OWNER" rev-parse "$EXEC:docs/ISSUE_84_SCOPE_QUALIFICATION.md")" = e27d6ee239a495b4726f5417a6e6043e62fcef6e
    git -C "$OWNER" show "$EXEC:.handoff/issue-84/slice-1-continuation.md"
    git -C "$OWNER" fetch --no-tags --no-prune origin refs/heads/main
    test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$BASE"
    test "$(git -C "$OWNER" rev-parse "$BASE^{tree}")" = 658e2397d9a61be8e60013967402288d30fcbd41
    SCRATCH=$(mktemp -d /tmp/nemovox-issue84-s1-cont-XXXXXXXX)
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
    git -C "$WT" diff --name-status "$OLD" "$EXEC" > "$PRIVATE/identity/old-to-current.paths"
    git -C "$WT" diff --binary "$CARRIER" "$EXEC" > "$PRIVATE/identity/central-correction.patch"
    git -C "$WT" diff --exit-code "$OLD" "$EXEC" -- src scripts tests web pyproject.toml .github configs AGENTS.md docs/ISSUE_84_SCOPE_QUALIFICATION.md > "$PRIVATE/identity/unchanged.diff"
    git -C "$WT" rev-parse HEAD HEAD^{tree} > "$PRIVATE/identity/candidate.git"

Expect only original four evidence files plus corrected original handoff and new continuation file between OLD and EXEC. Inspect full delta and verify exact implementation/test/qualification blob IDs unchanged; record old and current trees. Original archive retained at /tmp/nemovox-issue84-s1-yMupDmWT/nemovox-issue84-slice1-private.tar.gz; no extraction/reupload required, only reference original accepted archive SHA and plan digest. Do not make missing old scratch a blocker when Central already received its bytes. Record current interpreters, actual host/harness identity and owner before/after. Done: authenticated corrected source, equivalence of executable and control inputs, old evidence retained at original identity.

## T2 — fresh cheap exact-head gate and freeze equivalence

Use existing interpreter commands, not a different verification producer. Full CPU fallback is cheap and includes focused cases; do not repeat focused suites separately, do not repeat T3 archive/natural work. Exact new head full CPU and fresh whitespace/import/compile remain required; prior successful suites are retained original evidence, not relabeled. No live inference before all current required checks pass.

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
    runcheck whitespace git diff --check "$BASE"...HEAD
    runcheck primary-import "$PY" -c 'from pathlib import Path; import nvidia_transcribe.recording_context as r; import scripts.issue84_scope as q; import scripts.qualify_issue84_scope as d; root=Path.cwd(); assert Path(r.__file__).resolve().is_relative_to(root/"src"); assert Path(q.__file__).resolve().is_relative_to(root/"scripts"); assert Path(d.__file__).resolve().is_relative_to(root/"scripts")'
    runcheck studio-import "$STUDIO_PY" -c 'from pathlib import Path; import nvidia_transcribe.recording_context as r; import scripts.issue84_scope as q; root=Path.cwd(); assert Path(r.__file__).resolve().is_relative_to(root/"src"); assert Path(q.__file__).resolve().is_relative_to(root/"scripts")'
    runcheck compile "$PY" -m compileall -q src scripts tests
    runcheck primary-full "$PY" -m pytest -m "not gpu" -ra
    runcheck studio-full "$STUDIO_PY" -m pytest -m "not gpu" -ra
    runcheck plan "$PY" -m scripts.qualify_issue84_scope check --root "$WT" --commit "$EXEC" --output "$PRIVATE/plan.json"
    runcheck freeze-parity "$PY" -c 'import json,sys; from nvidia_transcribe.recording_context import digest; p=json.load(open(sys.argv[1])); assert p["source"]["commit"]==sys.argv[2]; assert p["source"]["tree"]==sys.argv[3]; assert p["plan_sha256"]==digest(p["plan"])=="aef7b00f5c7dd31c92435f4dcec057afdf11d21bdd642ae3bd1e8ddf83d035db"; j=p["plan"]["jobs"]; assert len(j)==27 and len({x["request_sha256"] for x in j})==18==p["physical_requests_max"]; assert all(digest(x["request"])==x["request_sha256"] for x in j)' "$PRIVATE/plan.json" "$EXEC" "$TREE"

If a required check fails, preserve logs, run other independent safe checks if useful, no inference. Scope for mechanical repair: routine shell/path/environment/permissions, and unambiguous whitespace/safe static fixes within new candidate additions, including continuation Markdown when only whitespace and no instruction meaning changes. Preserve authenticated initial blobs and complete diff; at most one consolidated non-force repair commit, exact-parent/readback, re-admit and rerun required gates, original plan digest MUST remain identical. Source repair restricted to unambiguous mechanics of the three staged Python/test files or whitespace in the two handoff files, no historical packet edits. No semantic changes, changed tests/expectations, new dependencies, fixture/rubric/limits, config/services/model changes, or validation bypass. If source/contract defect changes semantics, return typed blocker. No repeated scoring or retry after any model dispatch. Done: exact new required CPU receipts, unchanged frozen plan; original exposed/natural missingness retained.

## T3 — execute the original previously unexecuted native campaign

Read corrected slice-1.md T4 and unchanged qualification design. Original T3 already adjudicated; no search or evidence regeneration. Only after current T2 passes. Same owned Qwen4 resource, unchanged runtime 0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598, canonical registry; no unrelated eviction, installation or fallback. Actual live run only once on fresh output leaf. Resolve registry from owner, safe with unset variable:

    cd "$WT"
    export PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1
    REGISTRY=$(printenv NEMOVOX_MODEL_RESOURCES || :)
    if test -z "$REGISTRY"; then REGISTRY="$OWNER/configs/model-resources.local.json"; fi
    case "$REGISTRY" in /*) ;; *) REGISTRY="$OWNER/$REGISTRY";; esac
    REGISTRY=$(realpath -e "$REGISTRY")
    test -f "$REGISTRY"
    runcheck gpu-before nvidia-smi
    runcheck live "$PY" -m scripts.qualify_issue84_scope run --root "$WT" --commit "$EXEC" --registry "$REGISTRY" --output "$PRIVATE/native" --confirm-live || :
    runcheck gpu-after nvidia-smi || :

Inspect actual exits, original journal and terminal state. No rerun or further dispatch if unknown/interrupted. Original caps unchanged: 27 ceiling (18 distinct requests frozen), one owned session, no retry, max_tokens 4096, thinking 2048, timeout 180s, 180000 uncached work tokens, 900 native wall, 1200 elapsed incl release. No new judge, ASR, MT, exposed/natural scoring or other acquisition. Keep original run root, even failure. If complete verify source/plan equality and freeze native tree including hidden journal before read-only replay:

    runcheck run-plan-parity "$PY" -c 'import json,sys; p=json.load(open(sys.argv[1])); q=json.load(open(sys.argv[2])); a=json.load(open(sys.argv[3])); assert p["plan"]==q and p["plan_sha256"]==a["plan_sha256"] and p["source"]==a["source"]' "$PRIVATE/plan.json" "$PRIVATE/native/plan.json" "$PRIVATE/native/admission.json"
    (cd "$PRIVATE/native" && find . -type f -print0 | sort -z | xargs -0 -r sha256sum) > "$PRIVATE/identity/native-before.sha256"
    runcheck replay "$PY" -m scripts.qualify_issue84_scope replay --root "$WT" --commit "$EXEC" --output "$PRIVATE/native"
    (cd "$PRIVATE/native" && find . -type f -print0 | sort -z | xargs -0 -r sha256sum) > "$PRIVATE/identity/native-after.sha256"
    cmp "$PRIVATE/identity/native-before.sha256" "$PRIVATE/identity/native-after.sha256"

Do not replay incomplete/unknown attempt. Inspect unique native receipts, exact request reuse, invalids, ownership/release, costs and zero-call replay. No local semantic grading. Scoped/unscoped equal requests are not causal contrasts. No claim of actual vision-acquisition savings. Done: original frozen native diagnostic complete with independently inspectable receipts or explicit remaining runtime/engineering blocker.

## T4 — incremental evidence delivery and stop

Use original T5 packaging principles with continuation-specific root, not original evidence directory. Required evidence matrix:
- A1 identity and exact delta/unchanged executable proof, fresh whitespace, primary/Studio import, compile and full CPU receipts (T1/T2; exact corrected source; original focused receipts retained). Private commands/logs/diff, public aggregate.
- A2 freeze equivalence and native admission, exact plan/requests/intents/terminals/results/summary including any incomplete state (T2/T3; original semantic digest and corrected source/runtime, distinct vs reused requests). Private originals; Central semantic pending.
- A2 exposed/natural: reference original accepted archive/manifest and Central adjudication above; no duplicate artifacts, no new claims. BLOCKED_EXPOSED/BLOCKED_NATURAL.
- A3 measured costs, ownership, GPU snapshots, lifecycle, native tree before/after and replay logs (T3; actual physical identities, release and zero calls). Private originals and public aggregate.
- Publication integrity/friction: exact source vs carrier and complete change inventory, screened summary/checks/friction/manifest, actual readback and private archive external hash. No raw private model/dialogue/reference, secret/config, full media, weights, venv or unrelated logs in GitHub or archive (private selected native raw responses/requests necessary for Central assessment only). Supporting current host version observations.
Create one private incremental archive under SCRATCH outside PRIVATE, mode 0600, standard-library tarfile/hashlib/json; explicit curated regular payloads, normalized relative paths, no traversal, duplicate, symlink or special entries, manifest per member bytes/SHA256/criterion/execution identity, no circular hash. Reopen verify every payload and exact inventory, external SHA/bytes/manifest SHA/count. Do not duplicate original private archive, retained originals or prior logs; reference original immutable identities. Retain partial failures and actual deviations; preserve original archive and branch evidence. Public packet exactly summary.json, checks.json, friction.yaml, manifest.json under .handoff/issue-84/evidence/slice-1-continuation. Screen all contents; allowlisted aggregate criterion states, source/base/tree and prior carrier, plan digest, actual counts/cost/release/replay, missingness, archive integrity and limitations, no private paths/IDs/dialogue or raw logs. Manifest lists other three hashes/bytes. Stage only four paths, inspect cached full diff and git diff --cached --check. Before commit and immediately before push check git ls-remote --refs origin refs/heads/issue/84 equals EXEC (capture actual exit); one non-force evidence-only commit, git push origin HEAD:refs/heads/issue/84, then git fetch --no-tags --no-prune origin refs/heads/issue/84 and verify FETCH_HEAD, direct parent EXEC, tree, four-path delta, all blobs/bytes. Ambiguous write inspect durable ref first, never force/rebase/reset. Check owner before/after and main exact BASE, preserve scratch. No PR, deployment, closure, activation or other mutation. No extra full campaign, no historical replay.
Return actual role/harness/workdir, original and corrected tested source/tree, evidence carrier/tree, exact original receipt references, per criterion state, actual command exits/counts, logical/physical/reused counts and measured costs, release/replay, invalid/unknown, all deviations/diffs, mutation flags and explicit missingness. Return GITHUB_EVIDENCE_ROOT, GITHUB_EVIDENCE_COMMIT, TESTED_SOURCE_SHA, EVIDENCE_REQUIRED_ARTIFACTS, EVIDENCE_INCLUDED_ARTIFACTS, EVIDENCE_MISSING_ARTIFACTS, EVIDENCE_PRIVACY_CHECK, EVIDENCE_INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED, PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE, PRIVATE_ARCHIVE_UPLOAD_REQUIRED, CENTRAL_REVIEW_ATTACHMENT_REQUIRED, EVIDENCE_ARCHIVE_STATUS, EVIDENCE_ARCHIVE_PATH, EVIDENCE_ARCHIVE_SHA256, EVIDENCE_ARCHIVE_BYTES, EVIDENCE_MANIFEST, manifest SHA/count. Operator attaches incremental private archive. Stop at DIAGNOSTIC_COMPLETE (Central assessment pending, natural/exposed blockers remain), PARTIAL_BLOCKED_NATIVE, FAIL or STALE, with evidence. Central alone decides integration/mechanism/research disposition.

Canonical friction (separate from substantive failures):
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

Empty unredacted form:
    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"

Escalate semantic/design/API/schema/expected result change, weakening safety/tests/acceptance, authority conflict/moved branch, irreversible/out-of-scope mutation, credential exposure. Stop affected line, continue independent admissible work, no additional authorization for declared operations. No new production or experimental objective.

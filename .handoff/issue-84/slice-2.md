# Issue #84 slice 2 — final discriminating grounding investigation

Repository fvanevski/nemovox; #84 under #80; existing branch issue/84; no PR. This contract supersedes the completed slice-1 execution tasks, not their frozen criteria or negative evidence. Governing AGENTS.md and docs/ISSUE_84_FINAL_GROUNDING.md. Central owns all substantive changes and final assessment. No production paths, editorial policy, source/owner authority, default/opt-in, service or model changes. No historical replay, repeat natural search, external data acquisition or new dependency/model installation. No independent natural promotion claim. Complete all admissible work in this single handback.

## Identity and authority

BASE=70e8387c740d637087a8520e2104c2af38210986
BASE_TREE=658e2397d9a61be8e60013967402288d30fcbd41
PREDECESSOR=1fdfe7d745fae8dd1c37e9719868e3fdf4594c5e
PREDECESSOR_TREE=90ef7b19cc66e1fffc8c91ce98e4dd9346a88060
EXEC/TREE/INSTR_BLOB are the exact current Central-staged identities in kickoff. Prior evidence carrier 6616712d717349fb8d9d2013cf257d5a0fee5ef8 preserved. Prior original private archive SHA256 20ff86fdf6a2a6cedbcec909692ec66b726cc248b8d815a01940384078867cff and continuation archive d83ecdb24bd2dba093830ebd78546306533e9815b0d56ffcf85d59212ed76e32 adjudicated in predecessor; no duplication/re-execution. BLOCKED_EXPOSED/BLOCKED_NATURAL retained. Prior runtime fingerprint 0c2e2a7914b1e45594362f0356e1cd7107857f5fb94896449876b79bf3c36598.

LOCAL_AGENT_PRIMARY=build
LOCAL_AGENT_HARNESS=codex
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
REMOTE_UPDATE=allowed
SOURCE_REMOTE_UPDATE=allowed
EVIDENCE_REMOTE_UPDATE=allowed
EVIDENCE_ROOT=.handoff/issue-84/evidence/slice-2
EVIDENCE_PACKET_REQUIRED=yes
EVIDENCE_ARCHIVE_REQUIRED=yes
PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE=yes
PRIVATE_ARCHIVE_UPLOAD_REQUIRED=yes
CENTRAL_REVIEW_ATTACHMENT_REQUIRED=yes
REPOSITORY_VERIFY_AUTHORITY=local-fallback unless Central supplies exact-head trusted Actions receipt
INDEPENDENT_PR_REVIEW=central-owned
LIVE_DATASTORE_CORROBORATION=not-applicable

Authorized reversible work: isolated worktree and scratch, exact branch fetch, direct staged CPU/native producers, actual owned worker/session acquisition/release only, private/screened evidence publication. Mechanical remediation before any scored dispatch only, one consolidated commit on issue/84 if needed: whitespace/EOL, obviously semantics-preserving static/import or quoting/path correction in newly staged files, including handoff whitespace; inspect entire diff. Never change fixture, expected output, association, schema, prompt, eligibility, validation, runtime settings, budgets or acceptance. No change to prior evidence or pre-existing production files. Routine host shell/path/environment recovery allowed without a handback, provided it preserves the exact commands' function and evidence identity. No semantic or subsystem remediation. If exact native runtime/asset/registry/ownership unavailable, record typed blocker, no substitute. Stop all further model work after unknown native attempts, failed release, failed runtime/receipt/raw-log identity or failed replay. Preserve original receipts; no retries for revealed/invalid outcomes. No PR, merge, deploy, activation or closure. Do not modify owner checkout or unrelated services, data or repositories. No new GPU resource to power the agent.

Codex CLI remote reasoning; Antigravity interchangeable in ordinary phase under existing authorization. Codex first shell command and every raw shell action MUST use rtk proxy (RP-01), including initial Git/skill/instruction reads. Use `rtk proxy bash -ec '<literal block>'` or `rtk proxy git ...`; no bare shell probes. Use actual admitted route if alternate harness does not enforce RTK. Native Git and inspected sources authoritative; Serena/GitNexus/Probe only for genuinely unresolved dependency navigation. No local semantic-review child or separate agent campaign.

## T1 — admission and isolated exact source

Launch owner root is `/workspace/nvidia-transcribe`; verify origin is the exact repository without printing credentials (accept HTTPS or SSH canonical fvanevski/nemovox URL, no userinfo/token). In an admitted raw Bash block set `set -euo pipefail; umask 077` and bind EXEC/TREE/INSTR_BLOB from kickoff. Do not use placeholders literally.

    OWNER=/workspace/nvidia-transcribe
    BASE=70e8387c740d637087a8520e2104c2af38210986
    PREDECESSOR=1fdfe7d745fae8dd1c37e9719868e3fdf4594c5e
    test "$(git -C "$OWNER" rev-parse --show-toplevel)" = "$OWNER"
    origin=$(git -C "$OWNER" remote get-url origin)
    case "$origin" in https://github.com/fvanevski/nemovox|https://github.com/fvanevski/nemovox.git|git@github.com:fvanevski/nemovox.git|ssh://git@github.com/fvanevski/nemovox.git) ;; *) exit 2;; esac
    git -C "$OWNER" fetch --no-tags --no-prune origin refs/heads/issue/84
    test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$EXEC"
    test "$(git -C "$OWNER" cat-file -t "$EXEC")" = commit
    test "$(git -C "$OWNER" rev-parse "$EXEC^{tree}")" = "$TREE"
    test "$(git -C "$OWNER" rev-parse "$EXEC^")" = "$PREDECESSOR"
    test "$(git -C "$OWNER" rev-parse "$EXEC:.handoff/issue-84/slice-2.md")" = "$INSTR_BLOB"
    git -C "$OWNER" show "$EXEC:.handoff/issue-84/slice-2.md"
    git -C "$OWNER" fetch --no-tags --no-prune origin refs/heads/main
    test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$BASE"
    test "$(git -C "$OWNER" rev-parse "$BASE^{tree}")" = 658e2397d9a61be8e60013967402288d30fcbd41
    test "$(git -C "$OWNER" rev-parse "$PREDECESSOR^{tree}")" = 90ef7b19cc66e1fffc8c91ce98e4dd9346a88060
    SCRATCH=$(mktemp -d /tmp/nemovox-issue84-s2-XXXXXXXX)
    WT="$SCRATCH/candidate"
    PRIVATE="$SCRATCH/private"
    PUBLIC="$SCRATCH/public"
    mkdir "$PRIVATE" "$PRIVATE/identity" "$PRIVATE/checks"
    git -C "$OWNER" rev-parse HEAD > "$PRIVATE/identity/owner-before.head"
    git -C "$OWNER" status --porcelain=v1 --untracked-files=all > "$PRIVATE/identity/owner-before.status"
    git -C "$OWNER" worktree add --detach "$WT" "$EXEC"
    test "$(git -C "$WT" rev-parse HEAD)" = "$EXEC"
    test -z "$(git -C "$WT" status --porcelain=v1 --untracked-files=all)"
    git -C "$WT" diff --name-status "$PREDECESSOR" HEAD > "$PRIVATE/identity/central.paths"
    git -C "$WT" diff --binary "$PREDECESSOR" HEAD > "$PRIVATE/identity/central.patch"
    git -C "$WT" rev-parse HEAD HEAD^{tree} > "$PRIVATE/identity/candidate.git"
    git -C "$WT" ls-tree HEAD scripts/issue84_grounding.py scripts/issue84_media.py scripts/qualify_issue84_final.py scripts/issue84_packet.py scripts/issue84_slice2_host.sh tests/test_issue84_final.py docs/ISSUE_84_FINAL_GROUNDING.md .handoff/issue-84/slice-2.md > "$PRIVATE/identity/central.blobs"
    printf '%s\n' "$SCRATCH"

Review exact full delta against eight new paths listed in ls-tree; verify previous blobs and production paths unchanged, no unexpected files. Persist safe variables for subsequent Bash calls using an owner-private binding file under SCRATCH outside PRIVATE, or rebind literal values; never source arbitrary owner environment files. Record actual harness/version, interpreter versions and identities, source and tree. No source rerun from owner checkout. `OWNER`, `WT`, `PRIVATE`, `BASE`, `PREDECESSOR`, `EXEC`, `TREE` exported for host script invocation.

## T2 — exact-head deterministic fallback and freeze

From authenticated WT, use the following command in an admitted raw Bash invocation with bound/exported variables (first capture actual exit, do not overwrite logs):

    export OWNER WT PRIVATE BASE PREDECESSOR EXEC TREE
    cd "$WT"
    bash scripts/issue84_slice2_host.sh validate

The staged runner records required `git diff --check "$BASE"...HEAD`, unchanged production, exact imports in both .venv and .venv-studio, compile, Bash syntax, focused tests, both full non-GPU suites, and freeze. Frozen canonical plan digest 81c2f3141783a71bf06f35f0412525c154b4c2ed0f7f1d91097e27068a55b1e8, 12 cases, 42 logical, 25 distinct requests, 17 planned exact reuses. Central-only rubric digest 92511558dfe76e5538139e3a8388ad12b02099261064fe9eaeb4c97313d0aae1; not needed by local execution, do not request or feed reference keys. No model dispatch until all gates pass. Frontend unchanged: reuse accepted main frontend evidence only, not new execution claim. Local fallback covers exact-head full CPU; don't rerun separate original slice-1 focused suites. If mechanical remediation needed, preserve original failed logs and diff before any repair; do not reuse existing check output roots. One non-force exact-parent source fix commit after bounded independent diff inspection, no tests weakened. Immediately before push verify `git ls-remote --refs origin refs/heads/issue/84` matches prior EXEC; authenticate new commit/tree, fetch exact branch with no-tags/no-prune, verify readback and rerun all required gates at new clean worktree. Keep original failed logs in new PRIVATE/identity/pre-repair (not overwritten). No change after any scored dispatch. If unambiguous mechanical repair unavailable, retain FAIL and package independent admissible evidence.

## T3/T4 — single consolidated host campaign

After validation pass, from same exact candidate worktree with same exported variables:

    cd "$WT"
    bash scripts/issue84_slice2_host.sh run

The runner builds bounded offline synthetic clips first, then controlled native campaign, verified read-only replay, actual media preparation and bridge campaign/replay if eligible. Read exact producer logs and exits; do not re-invoke the run on an existing output root. Phase A one owned Qwen4 native session, 25 physical/42 logical, cap 36, 3072 total/1024 thinking, 180s per request, 180000 work, 900s native, 1200s elapsed. Record exact terminal vs semantic payload outcome separately; complete output-limit shadow JSON only diagnostic, never admitted. Preserve all invalids and actual original raw start/done rows before owned release; driver checks actual native digest and wire preimage. No new judge or local grading. Frozen plan and original responses to Central.

Bridge: at most three 18s locally generated clips with actual available eSpeak/eSpeak NG voices, ffmpeg/ffprobe/Fontconfig, glyph coverage checked. No downloading or installing; record missing JA or other voices, TTS warnings, actual media and construction hashes. Do not claim pronunciation or acoustic truth solely from script. Do not change recipes or regenerate to elicit a particular ASR error. Actual installed MOSS one recording pass per built clip, 1 ordinary occurrence MT pass (canonical Hy-MT3 and only objective-failure fallback PLaMo), 12 occurrences max/clip, 36 total. Registry/accepted specialist bindings verified by producer; no new model or connected hypotheses. Measured 300s per clip/900s total pre/post; in-flight canonical worker timeouts govern, don't force terminate and retry. Keep actual raw ASR/MT source/owner/time and receipts. GPU before/after every clip; worker exit and Qwen sampled release distinct evidence. No suppression/splitting, ambiguous/missing boundary retained. Bridge Qwen4 session: at most 9 frame requests, 9 grounding requests, 18 physical, 100000 work, 600 native seconds, 900 elapsed incl release, same native settings. Actual frame-only extraction, no construction manifest in request; only valid observed marker/literal may feed downstream. Derive and freeze actual observed downstream plan before dispatch; no injection of gold if actual observation fails. No-repeat acquisition, shared actual native observations across arms. If no prepared media, record blocker, no acquisition. If failed preparation or unknown/ownership/runtime/receipt problem, stop further model work. Other independent CPU checks and evidence packaging remain admissible. If one language/tool unavailable, still finish all other eligible clips and controlled study. Mark actual missing opportunity and no favorable sampling. Runtime binary/source linkage remains unverified unless original directly bound evidence already exists; do not initiate engine campaign.

Both native sessions require exact receipt inventory, no unknown attempts, GPU snapshots and release, raw log digests, replay zero calls and identical before/after native tree including hidden journal. Read logs with `tail -n 6 "$file1" "$file2"`, not obsolete multi-file `tail -4`. Actual raw log rows are private; never include unbounded engine logs, token arrays or host config in GitHub. Driver status DIAGNOSTIC_COMPLETE is execution only, not qualification. Full controlled semantic screen and bridge evidence are Central-only adjudication. Native cost aggregate and per-pair distinct-valid/diagnostic/all-settled ratios; 1.5x bound retained. Record actual opportunities, no extrapolation to natural quality or avoided acquisition. No additional local experiment.

## T5 — evidence and publication

Criterion -> required original artifact -> producer -> identity/comparison -> privacy:
- A1 source/deterministic: identity/central patch, blob and tree inventory, owner pre/post, exact command/exit/log for all required checks; T1 and validate, BASE/PREDECESSOR/EXEC/TREE, actual candidate imports; private originals, public aggregate.
- A2 controlled: freeze.json, complete plan and all requests/intent/terminal/raw rows and journal/results/summary; controlled and replay, 42 logical/25 distinct, exact plan SHA and request joins, compare actual English/roles after return; private. Prior exposed/natural missingness referenced, not duplicated.
- A2 bridge: media/ original recipe, rendered frames and wav/mux hashes, actual tool/voice/font diagnostics (no font bytes), prepared/ original contracts/native/MT checkpoint/receipt and owner projections, bridge/ vision and grounding complete plans/results/journals, gaps. Build/prepare/bridge, actual independent synthetic parent construction, observed vs intended separated, no natural claim. Private originals. Never publish raw media or response content.
- A3 cost/lifecycle: actual GPU snapshots, native cost receipts with raw start/done identity, measured ceilings, request reuse, matching all-settled and valid pairs, lifecycle and before/after replay tree hashes, actual release and worker exits; private originals, screened aggregate. Preserve unknown or missing terminal explicitly.
- Publication: state and friction, original external archive SHA/bytes/manifest/count, exact public four files with manifest, prior source vs carrier direct parent, complete path delta and remote blob/byte readback. No private transcript/audio/frames, host path/config/secrets, weights, font files, full unrelated logs or reversible token arrays in GitHub.

Preserve all admissible partial evidence. If runner terminated before writing state.json, record actual blocked status (PARTIAL_BLOCKED or FAIL; STALE if branch moved) and frozen plan SHA in state.json using `scripts.issue84_media.write` exclusive file; do not manufacture completed execution. Record actual local harness/versions, exact identities, command failures, observed limitations, explicit required/missing artifact list and canonical friction.yaml in PRIVATE. Before sealing check owner before/after and main ref unchanged, record actual `git ls-remote --refs origin refs/heads/main` (no credentials). `git -C "$OWNER" rev-parse HEAD` and `git -C "$OWNER" status --porcelain=v1 --untracked-files=all` into identity/owner-after.*, compare with prior. Inspect private inventory for secrets and nonrequired sensitive data; only curated new synthetic media, execution receipts and code/evidence. Preserve required originals, block unsafe publication rather than silently omit. No duplicate previous archives. Actual archive and screened packet generated by staged producer:

    cd "$WT"
    export PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1
    ARCHIVE="$SCRATCH/nemovox-issue84-slice2-private.tar.gz"
    "$OWNER/.venv/bin/python" -m scripts.issue84_packet --private "$PRIVATE" --public "$PUBLIC" --source "$EXEC" --tree "$TREE" --base "$BASE" --output "$ARCHIVE"

It refuses unexpected root/path/symlink/weights/fonts and bounds each member to 64 MiB and total 256 MiB; known host-font scratch symlink excluded. Reopened manifest and all member SHA/size verified, mode 0600, archive external hash. Review `summary.json`, `checks.json`, `friction.yaml`, `manifest.json` in PUBLIC in full for privacy and exact actual values. No public raw native logs or reference keys. Publish exactly these four files under `.handoff/issue-84/evidence/slice-2` in existing detached WT (directory must not exist), `git add --` four exact paths, inspect full cached diff, `git diff --cached --check`. Before commit and immediately before push verify actual `git ls-remote --refs origin refs/heads/issue/84` matches EXEC; one evidence-only commit and non-force `git push origin HEAD:refs/heads/issue/84`. Then `git fetch --no-tags --no-prune origin refs/heads/issue/84`, verify FETCH_HEAD carrier, direct parent EXEC, actual tree and exact four-path delta, readback every file/blob/bytes against sealed PUBLIC. Ambiguous mutation inspect durable ref before any retry; never force, rebase or reset. If head moved, STALE; no push. Original archive preserve outside WT; postseal publication receipt outside archive. Recheck owner/main unchanged. No PR or issue changes.

Return actual status DIAGNOSTIC_COMPLETE/PARTIAL_BLOCKED/FAIL/STALE, per criterion and per phase actual counts, formal vs shadow/unknown statuses, cost, GPU/ownership, replay, native bridge missingness, exact source/tree, evidence carrier/tree and full path identities, all deviations, no semantic verdict. Required fields: TESTED_SOURCE_SHA, GITHUB_EVIDENCE_ROOT, GITHUB_EVIDENCE_COMMIT, EVIDENCE_REQUIRED_ARTIFACTS, EVIDENCE_INCLUDED_ARTIFACTS, EVIDENCE_MISSING_ARTIFACTS, EVIDENCE_PRIVACY_CHECK, EVIDENCE_INTEGRITY_CHECK, EVIDENCE_ARCHIVE_STATUS, EVIDENCE_ARCHIVE_REQUIRED, PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE, PRIVATE_ARCHIVE_UPLOAD_REQUIRED, CENTRAL_REVIEW_ATTACHMENT_REQUIRED, EVIDENCE_ARCHIVE_PATH, EVIDENCE_ARCHIVE_SHA256, EVIDENCE_ARCHIVE_BYTES, EVIDENCE_MANIFEST, manifest SHA/count, actual publication readback. Operator attaches private archive to Central. Stop at handback; no further live work or promotion.

Canonical GHDEV-10 friction record (always include; use actual values, no secret paths/credentials):

    COMMAND_SHAPE_FRICTION:
      encountered: "yes"
      events:
        - scenario: "<short task scenario>"
          requested_shape: "<bounded sanitized submitted shape>"
          effective_shape: "<actual shape|same-as-requested|unknown>"
          rewrite_provenance: "<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>"
          event_kind: "<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>"
          execution_effect: "<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>"
          correction_or_annotation: "<decisive error or corrected shape>"
          replacement_shape: "<successful replacement|none>"
          recipe_reference: "<GHDEV-10 key|none>"
          resource_reference: "<repository/plugin reference|none>"
          contract_conflict: "<yes|no|uncertain>"
          durable_gap_candidate: "<yes|no|uncertain>"
      omitted_sensitive_values: "<yes|no>"
    COMMANDS_MATCH_HANDOFF: "<yes|no>"

Empty unredacted form:

    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"

Escalate only semantic/design/acceptance changes, unsafe/irreversible mutation, authority conflicts, new dependency/model/service, credential exposure or stale branch. Ordinary in-scope host execution is authorized; continue independent safe work and preserve evidence without unnecessary handbacks.

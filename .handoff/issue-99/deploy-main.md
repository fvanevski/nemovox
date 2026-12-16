# Issue #99 — consolidated merged-main activation and fresh-process acceptance

Operator authorized formal review, squash merge, merged-main Verify, and this
single host deployment/acceptance campaign. Central retains final adjudication,
source fixes and tracker disposition. No further PR, research, model invocation,
historical reconstruction, dependency installation or full test-suite rerun.

## Exact authority

OWNER=/workspace/nvidia-transcribe
BASE=37493b3abc88fbe903404e148802a6dc86096f5d
BASE_TREE=e9b7f02675acb220f8b92e0e3e0c84749b9c8270
TARGET=40b305b51c8b5fbac7102e677ebcb83995ee3bd1
TREE=8da992cc9c40115d1989302a2b1f73a3e886d698
REVIEWED=82c67a879223ef40885b66a8fca39ffc76c650b8
PR #102; formal APPROVED review 6376200365; Codex clean exact head.
Host test source 9affacb6996e1905b0dbd5f2267a8e8090230293,
tree 8fb1b4d69b8b3852303ba5be928a166f114cd79b; 11 focused tests passed
with actual owner interpreters. Two evidence-only commits authenticated.
Merged-main push Verify 49854086819 attempt 1 PASS, 1229 backend/16
frontend, build/import/compile. Full log SHA256
bc824cd15c3a7bd2a5f2802aa604e9bf48f53017e43e4014e99bc970c320a22a.
Reviewed and merged trees equal; sole merged parent BASE. Issues #99/#96 open.
CARRIER, CARRIER_TREE, INSTRUCTION_BLOB supplied by kickoff. Carrier is
NOT deployment target. Sole carrier delta relative to TARGET tree must be
this instruction file. Do not deploy or merge carrier.

Read TARGET AGENTS.md, docs/gui/EXECUTION_PROVENANCE.md, current
studio_api.py, execution_provenance.py, studio_review.py, studio_exports.py,
cli.py and resource_lifecycle.py as needed for actual receipts and admission.
Use prior verified #97 acceptance (issuecomment-7755705300; source BASE)
and #93 deployment mechanics in exact historical
3834295022f78659e28ecea8c818844b28df8be0:.handoff/issue-93/deploy-main.md
(blob 5bf602a8fef5af0e79a76745c6637cc7a5aec5fd) only for unchanged
service/environment/preservation mechanics; not its native witness,
frontend rebuild requirement, or old source/model target.
Codex CLI or Antigravity build-equivalent native permissions, interchangeable.
Use actual native Bash/Git/systemctl/curl and owner Python; record actual
harness and RTK route, honor guards. No operator prep or duplicate approval.
Only routine bounded host deployment/integration recovery authorized.
No edits to tracked source, tests, units, registry, env or model files.
No external service changes, force-push, branch rewinds or remote writes.

## D1 — Authenticate preimage and idle admission

Use a persistent Bash environment, explicit commands/exits, private logs:
    OWNER=/workspace/nvidia-transcribe
    BASE=37493b3abc88fbe903404e148802a6dc86096f5d
    TARGET=40b305b51c8b5fbac7102e677ebcb83995ee3bd1
    TREE=8da992cc9c40115d1989302a2b1f73a3e886d698
    PY="$OWNER/.venv/bin/python"
    STUDIOPY="$OWNER/.venv-studio/bin/python"
    UNIT=nemovox-studio.service
    API=http://127.0.0.1:8765
    cd "$OWNER"
    git remote get-url origin
    git fetch origin main issue/99
    test "$(git rev-parse origin/main)" = "$TARGET"
    test "$(git rev-parse origin/issue/99)" = "$CARRIER"
    test "$(git cat-file -t "$TARGET")" = commit
    test "$(git rev-parse "$TARGET^{tree}")" = "$TREE"
    test "$(git rev-parse "$TARGET^")" = "$BASE"
    test "$(git rev-parse "$CARRIER^{tree}")" = "$CARRIER_TREE"
    test "$(git rev-parse "$CARRIER:.handoff/issue-99/deploy-main.md")" = "$INSTRUCTION_BLOB"
    git diff --name-status "$TARGET" "$CARRIER"
    git diff --name-status "$BASE" "$TARGET" -- web pyproject.toml
    git status --porcelain=v1 --untracked-files=all
    git diff --exit-code
    git diff --cached --exit-code
    gh run view 49854086819 --repo fvanevski/nemovox --json headSha,status,conclusion,event,jobs
    umask 077
    RUN=$(mktemp -d /workspace/nemovox-99-deploy.XXXXXXXX)
    mkdir -m 700 "$RUN/host-private" "$RUN/evidence"
    git -C "$OWNER" worktree add --detach "$RUN/candidate" "$TARGET"

Verify origin, exact remote selectors and CI before activation. For owner
checkout specifically record current commit/tree and branch or detached
state; admit clean BASE, or already TARGET with authenticated ancestry and
prior acceptance preimage. No unexplained source drift, untracked collision,
or destructive cleanup. Preserve prior #97 and #99 scratch/evidence.
Only web/README.md changed under web, no dependency manifest change.
Do NOT rebuild frontend or reinstall dependencies. Authenticate actual
installed dist and served index/assets; retain byte-identical dist.
If installed baseline or served assets unexpectedly differ, diagnose
without replacing them speculatively. Do not invent a new build campaign.

    systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID -p InvocationID -p ExecMainStartTimestampMonotonic -p FragmentPath -p DropInPaths -p WorkingDirectory -p ExecStart
    ss -H -ltnp 'sport = :8765'
    ss -H -ltnp 'sport = :18082'
    curl -fsS "$API/api/health"

Read actual old PID /proc/<pid>/environ privately as NUL-delimited bytes.
Use Python env dict for child diagnostics, not shell evaluation or dotenv.
With actual service environment and owner paths resolve StudioConfig.from_env,
CLI Python (must match actual owner configured interpreter, not assumed),
job/upload/media/export roots, resource/lifecycle configs and ModelLifecycle
lock_path/selected_journal. Bind original unit fragment/drop-ins and relevant
stable effective env/config/dependency identities via hashes, not raw values.
Compare fresh process against same set later; distinguish invocation-specific
variables. Require genuine active accepted Studio source/import/argv/cwd and
loopback ownership. If already TARGET, prove existing actual loaded epoch
rather than claiming source HEAD proves running code. No alternate server.

Inspect all job.json states and actual app-owned queue, no queued/running
jobs; require no current selected journal, owned model worker/listener
or unresolved in-flight work. Use actual effective lifecycle path: read-only
nonblocking flock on existing regular owner-only lock file (check permissions
and journal while held; release before restart); if absent verify absence
without creating unrelated state. Do not invoke recovery against a present
journal; no unknown-attempt clearing. Normal Studio startup reconciliation
may acquire/create its normal cooperative lock; distinguish that from a model
stage. No GPU free-capacity gate for this inference-free witness, no external
GPU service changes. Observe existing owned unit/listener/journal status
before and after. Operator must not submit concurrent jobs during campaign.

Prospectively capture preimage of all existing job.json, selected/recording
contracts, provenance/semantic checkpoints, rendered/preview evidence and
receipted exports, old dist, configs, uploads and retained original evidence
within app-owned scope. Use opaque relative-path keys, byte counts/SHA256
for relevant original small files; do not rehash large original media/weights:
record presence/size/inode/mtime for large media and explicitly distinguish
metadata preservation from byte proof. No symlink traversal or unrelated
filesystem scan. For old exports outside admitted roots use original receipt
identity and report unavailable if unsafe, never read arbitrary files.
Record exact inventory and exclusions. Preserve original full private maps.
New synthetic job/child parent comparisons below must be complete byte hashes.
Require actual preimage before mutation; no retroactive reconstruction.

In isolated candidate worktree, using actual service env with PYTHONPATH
overridden only for candidate inspection, PYTHONDONTWRITEBYTECODE=1,
verify owner CLI and Studio interpreter imports resolve to candidate source
(nvidia_transcribe, execution_provenance, cli, studio_api and
scripts.evaluate_semantic_review as appropriate). No second live Studio
worker and no model acquisition. Record actual import identities and
versions. Compare baseline/target source and existing configuration.
Stop before activation on material mismatch.

## D2 — Reversible source activation

Immediately before stop recheck remote main, source preimage, idle queue,
lease/journal and listener ownership. Only stop/restart actual admitted
nemovox-studio.service. Do not touch unrelated services or restart healthy
model engines. From OWNER:
    systemctl --user stop "$UNIT"
    systemctl --user show "$UNIT" -p ActiveState -p MainPID
    # establish old PID and owned loopback listener are gone
    git merge --ff-only "$TARGET"
    git rev-parse HEAD 'HEAD^{tree}'
    systemctl --user start "$UNIT"
    systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID -p InvocationID -p ExecMainStartTimestampMonotonic -p WorkingDirectory -p ExecStart
    curl -fsS "$API/api/health"

If accepted owner checkout is detached BASE use git switch --detach TARGET
rather than branch merge. If already exact TARGET, do not repeat advancement;
still obtain genuinely fresh service invocation unless existing fresh target
process is independently established after authorized activation, in which
case do not redo it solely to regenerate a receipt. No branch reset/rewind.
Require exact target/tree, no tracked dirty changes, prior untracked files
preserved. Dist remains unchanged. No daemon-reload or unit/config/env changes.
Bounded readiness 60s; fresh PID/start/invocation, actual /proc executable,
cwd, argv identity, effective environment and actual owner interpreter
imports of exact TARGET. Confirm loopback and healthy public API, existing
served index and entrypoint assets match unchanged authenticated dist bytes.
GET /api/health, /api/resource-status, /api/translation-backends read-only.
Capture pre/post stable config/env and installed frontend equality. Verify
actual loaded Studio identity through new job producer evidence D3, not
fresh diagnostic import alone.

If pre-submission activation fails, only with positively idle verified
service/lease, restore authenticated BASE via detached checkout (retain
advanced local main ref) and unchanged prior dist/config, restart same unit,
verify old health and bytes. Preserve failure receipts. No automatic rollback
after witness submission or if job/attempt unknown or active. Do not repeat
deployment to manufacture pass. Escalate source/API defect to Central.

## D3 — Fresh ordinary public job and separate inference-free offline child

Use one authored English synthetic imported recording, NOT a historical
private recording or #97 native experiment. Public POST /api/jobs rejects
translator=none for subtitle tasks; use canonical specialist English->English
same-language bypass. Source review/evidence disabled; no model call.
CLI preflight resolves existing registry roles without requiring native
assets for same-language; preserve actual registry (do not substitute example
config). Actual request must exercise real HTTP admission and actual installed
CLI child; not direct runner.submit or TestClient. No instrumentation of the
live service, model mocks, extra model run, or synthetic success. Use fresh
fixture directory under actual admitted OWNER/outputs and fresh unique
subdirectory of actual admitted export root. Confirm both paths admitted,
never overwrite existing files. Freeze exact authored input prior to POST:
    FIXTURE=$(mktemp -d "$OWNER/outputs/nemovox-99-activation.XXXXXXXX")
    cat >"$FIXTURE/recording.contract.json" <<'JSON'
    {"source_language":"en","source":{"duration_s":5},"utterances":[{"id":"u1","source_text":"Synthetic provenance witness.","source_start":1,"source_end":3,"speaker_id":"S0"}]}
    JSON
    sha256sum "$FIXTURE/recording.contract.json"

(The here-document content/delimiter must be left-aligned in executable Bash.)
Generate witness-request.json with Python json serialization, supplying
absolute fixture and admitted unique export destination. Fixed substance:
    {"source":{"kind":"contract","value":"ACTUAL_FIXTURE/recording.contract.json"},"task":"subtitles","options":{"source_language":"en","target_language":"en","translator":"specialist","translation_review":"off","source_quality":"off","review_evidence":"off","ass_layout":"standard","formats":["srt","ass"]},"export":{"destination":"ACTUAL_NEW_ADMITTED_DIRECTORY","artifacts":["recording_contract","translated_contract","srt","ass"]}}

Omit adaptive_semantics, semantic_processing and other ordinary defaults.
Prevalidate with actual installed JobRequest and source admission
_read_transcription_contract_snapshot; inspect canonical CLI args and
same-language bypass. No model operation during validation.
Use a short private read-only observer of actual job-root states, CLI child
process and native unit/listener/journal during each invocation, bounded to
these new jobs. Very short child may finish before /proc sample; persisted
launch PID and actual producer PID/command/launch join are required, direct
/proc sample supporting (record unavailable if missed). No raw argv/env dumps
in handback. Freeze request hash and start timer; one actual submission:
    curl -sS -o "$RUN/host-private/submit.json" -w '%{http_code}\n' -H 'X-Nemovox-Request: 1' -H 'Content-Type: application/json' --data-binary @"$RUN/host-private/witness-request.json" "$API/api/jobs"

Require 202, positive job ID, reconcile durable job.json and GET /api/jobs/{id}
with terminal complete within 120s. Ambiguous submission: reconcile durable
state before any decision; never blindly repost. If active after bound return
PARTIAL, no cancellation. Require same-language bypass status and actual
ASR/source acquisition/MT/review skips, no native request receipts,
no checkpoint/native-attempt generation, no model unit acquisition; use
actual effective controls, stage history, recorded status, observed
lease/journal/unit and absence of new native receipt files, not mere
absence of one sampled process. No lifecycle lock reset. Observe actual
selected text/timing/owner and exact imported recording copy, four saved
exports, actual artifact downloads and both rendered formats. Use
GET /api/jobs/{id}/provenance, /artifacts, /exports, /preview and actual
listed download URLs. Capture actual HTTP status/content, reconcile hashes.
Read-only prior historical terminal job (select existing one without
provenance, if available, no raw private download) must report missing,
not current producing identity. If none exists, use scratch synthetic
absence control below and explicitly report historical route unexercised.

Require in actual new parent public projection:
- admission.state=verified; admission producer PID=actual fresh Studio
  MainPID; role studio_admission; actual producer commit/tree and current
  commit/tree TARGET/TREE, observed Git, package_tree_match true,
  tracked_dirty false, no source/repository movement, callable_state
  matched_callable_subset. Launch_state=verified and exactly one actual
  generate-subtitles launch. Studio invocation_id equals admission,
  distinct from child CLI invocation_id; launch PID equals child producer.
- Child selected/refined/SRT/ASS/render_metadata verified with actual
  content digests; selected/render roles and source/launch joins
  studio_launch_binding=verified, studio_child_source=matched_observed_package,
  actual target commit/tree/package/callable match, CLI entrypoint and
  command/request digests. Recompute request digest from actual job.json
  request using execution_provenance.digest; compare admission/launch/child
  request commitments, expected_command_sha256==command_sha256==launch
  command_sha256, studio_producer_sha256 joins. Preserve default-normalized
  request digest separately; do not claim it is identical to raw request.
- Archived recording operation=retained_copy, bytes exactly original
  authored input, refined references actual archived producer/content.
  Source originally historic/unattributed (missing) with matching input
  content hash, not falsely stamped generated ASR. Original selected
  producer vs renderer identity separate roles, same actual parent CLI
  invocation where expected.
- exports.state=verified; each of four actual exported file SHA256 matches
  reported exported_content_sha256 and actual admitted source receipt;
  no external original destination overwrite. GET provenance raw manifests
  via normal artifact download route must be 404, never request private
  checkpoints. Screen full public projections against raw paths/env/secret
  markers and fixture text (provenance endpoint must not contain dialogue).
  Download actual authored fixture artifacts separately (permitted synthetic).
  Compare visible cue text/time with downloaded SRT/ASS, retain synthetic bytes.

Before child, freeze complete parent byte map (all regular job files),
record selected SHA and original parent provenance manifest/marker SHA,
recheck idle/lease/journal. Freeze child request fixed substance:
    {"contract_sha256":"ACTUAL_PARENT_SELECTED_SHA256","options":{"formats":["srt","ass"],"ass_layout":"standard"}}
POST exactly once to "$API/api/jobs/$PARENT/rerender" with same mutation
header and content type, capture actual 202/id and terminal complete within
120s. No child export needed. Capture child actual CLI --re-render launch,
stage skips and same no-model checks. Require distinct CLI invocation/PID,
same fresh Studio invocation, exact target and source/launch binding for
child SRT/ASS, operation offline_render; retained selected operation
retained_copy references exact parent producer/receipt/content/root.
parent_selected links actual original parent. All original parent files
byte-identical after child; child selected bytes exactly equal. Use actual
canonical studio_review.verify_offline_delivery(child_root,
child_record["rerender"],child_record["request"]["options"]["formats"])
under installed owner source/env; reconcile preview and actual downloads.
Allow explained format metadata differences (e.g. ASS title), not changed
selected text, owner, or incompatible timing. No semantic superiority claim.

Use installed provenance.resolve on disposable copies of the synthetic
output only: copy exact parent output with marker/manifest, verify selected
receipt, change copied selected bytes and require mismatch; separately copy
only selected bytes without provenance and require missing; optional copied
manifest without marker or wrong expected_job -> detached. No tamper,
deletion or rewriting of real jobs. Reuse host regression for actual
alternate-package child and continuation/mismatch coverage; no live
deliberately misconfigured second service or repeated inference. Include
actual public response and exact scratch comparison outcomes.

Measure actual monotonic wall time for each public job (separate submit,
queue/terminal and observation timings if available), count launches and
artifacts, manifest+marker bytes by root/job, total storage, selected bytes.
Reuse accepted isolated capture/bind timing from original host receipt,
explicitly separate old source/measurement identity. No inference-free
control campaign or claim of incremental speedup. This qualifies
observational attribution, not complete memory attestation, historical
Frostwork source or semantic quality.

## D4 — Preservation and final active state

Repeat D1 inventory and compare original paths/presence/size/hash or
declared media metadata; exactly new synthetic fixture, two jobs and
four exports expected. Parent before/after map all bytes equal. Verify
current main/owner tree, fresh actual invocation, healthy endpoint, unchanged
unit/env/config/frontend and no active/queued jobs, owned model stage,
selected journal or listener 18082. Keep normal lock file if created by
startup; no deletion or reset. Preserve unrelated files, services and old
scratch/archive. If source or deployment boundary failed, return distinct
states and any rollback receipts; if witness failed after activation retain
observations and stop rather than replay. No remote write/issue closure.

## D5 — Required evidence matrix and delivery

All files in one mode0600 private conversation archive
"$RUN/nemovox-99-deploy-evidence.tar.gz". Host-private raw logs/env/config
and any prior private dialogue remain host-only. Include screened originals
for synthetic inputs/results and privacy-safe typed projections; no raw
provider reasoning/checkpoints, secrets, old private media, paths or full
env. Do not commit evidence or source. Use manifest paths relative to
archive root, safe unique regular files, SHA256 and bytes every payload,
exact target/tree/actual source and service epoch, criterion association,
privacy/omissions and terminal status; tar readback and archive hash/size.
Return archive as conversation attachment, not a local-only link.

D1 admission.json + before-map.json: exact ref/object/CI/instruction and
prior installed identity, native command receipts, owner preimage,
actual service config/env/lease and installed/served frontend hashes.
D2 activation.json: actual commands/exits (incl conditional no-op),
old/new invocation/PID/start/cwd/exe/import commitments, health/asset
checks and stable env/config comparison, rollback and exact owner tree.
D3 witness.json + parent-provenance.json + child-provenance.json:
actual public response bodies, HTTP receipt/status, exact two job IDs,
launch/request/producer/artifact joins and verified state, source/selected
input/output/renderer/parent/export hash comparisons, actual stage/skip
and no-native-work proof, actual cost counts/timings, scratch negative
outcomes, historical availability. Include public-safe authored fixture,
selected contract and SRT/ASS bytes for both, sanitized export receipt
and actual output/copy digests; original parent before/after byte maps,
actual artifact/preview comparisons. Keep raw paths in private map only.
D4 preservation.json + after-map.json: original comparison by same keys
and hashing policy, new inventory, service/config/env/frontend/release
status. D5 manifest.json, friction.yaml, actual command receipts/log
projection (raw local hashes and omitted data where needed).
Supporting: direct /proc child sample, prior logs, not required if actual
launch/PID/producer binding complete. Source and host evidence must stay
bound to actual target; prior qualification is not fresh execution.
Return PASS_EVIDENCE only if required D1-D5 pass; otherwise PARTIAL,
FAIL, BLOCKED or STALE with exact criterion, actual deployed state and
remaining independent evidence. No material scope/semantic/security change,
new model request, production source fix or issue closure by host.
Central adjudicates C3 and roadmap separately.

COMMAND_SHAPE_FRICTION:
  encountered=<yes|no>
  events:
    - scenario=<short repository/task scenario key>
      requested_shape=<bounded sanitized requested command>
      effective_shape=<bounded post-hook/runtime command|same-as-requested|unknown>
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

Empty:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"

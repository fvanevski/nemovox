# #93 final merged-main deployment and fresh-process acceptance

Operator has authorized the remaining work following exact-head PR #95 merge.
This is one host-bound deployment and public operational acceptance task.
Central retains final acceptance, source remediation and GitHub closure.
No new research, PR, semantic tuning, full test suite or host-integrity campaign.

## Authority and identities

OWNER=/workspace/nvidia-transcribe; TARGET=3ad948410d042d87423e310bc44c9b76c47388b5;
TREE=fba620887c7a91af2003dc61b9ade133bd0d142c;
BASE=86d2630d5ef33d274d8dd1451e18e20add1bbe6a;
BASE_TREE=51a24ed356e8307044f72a3ce1a0e7ac24268499.
Reviewed head ecaa9cf5c58d420793e255d74fbc43b83b2f86c6, identical
tree; review 6341751468; PR Verify 49421560896; clean Codex.
Merged-main Verify 49423377268, exact push SHA, attempt 1, PASS,
1178 backend/Studio and 16 frontend tests, import/compile/build.
Backend full normalized log SHA256 e7d8c4b5a6059d375007241bf0152b249660cf3b14e39faa8e15d89150a4dd03;
frontend e0b675261d1c38c6b3fb596746629d099e69e3546b127db75c74503e1e3760e1.
Workflow blob ad4761914b95b86127642a09afe70cf16cc4b16a unchanged.
#93 reopened after platform auto-close; #90 OPEN; #91/#92 closed.
Deploy TARGET, never instruction carrier.

Read exact TARGET AGENTS.md, .handoff/issue-93/c3-final-completion.md
(blob 269730beb948b3ba977e6850f8e7b595b898d9d0), relevant model-resource
configuration/lifecycle and current Studio API/exports/review consumers.
Accepted prior #92 activation: https://github.com/fvanevski/nemovox/issues/92#issuecomment-7706800870.
Use prior proven host mechanics from:
32e1e4efbb59bd7e45ac32f0e7ccb3178994b89e:.handoff/issue-92/accept-main.md
(blob fb4f56a63096178a5847c0aac625975111d28e15);
b5476e77dd9050663dd1df7b6f26fb04815703d5:.handoff/issue-86/deploy-main.md
(blob 40a590b2ee71eb3c1128379624089f825b569d92);
a836d3de8800230cf1181131718c254185e7a4de:.handoff/issue-80/deploy-main.md
(blob 19ee21d544d8f07a7dae4d8a84e8c98b7d4a35ce).
Only preservation, actual runtime/lease and installed consumer identity,
locked frontend build, reversible activation/rollback and evidence methods
apply, not historical targets, registry migrations, witness options or model
campaigns. No dependency, model, engine, unit, env or registry changes.

Retained evidence: W1-W5 at 3f59f68284043338058dbc6dac1136b724389596,
tree 624fe826a64be6648c849d68828338fabc673204. Public acceptance
https://github.com/fvanevski/nemovox/issues/93#issuecomment-7717665176.
Host archive /workspace/nemovox-93-c3-witness.5n03Eh/nemovox-93-c3-witness-evidence.tar.gz
15424 B, SHA256 f8f4de523cd0ebfbc516a77461e45f4e329b02eff601604531b41213081e5104.
Manifest cd5792be2c9a7a884cda25d8afe750d5b18805bb11b44d3093b0df3e744dcd48.
Verify archive and exact authored-recording.json member before using it
as the single exposed deployment fixture. No independent quality claim.
Original selected contract and prior private checkpoints remain untouched.
Reuse existing deterministic evidence, W1-W5 and #86/#92 operational evidence
where source, config, dependencies and actual runtime equivalence support it.
Do not relabel earlier receipts as fresh deployment observations.

## D1 — authenticate and preserve before mutation

Use Bash, actual command exits and private logs. Antigravity build-equivalent
or Codex CLI interchangeable with its effective wrapper rules. No need to
ask operator to prepare scratch or switch branch. From OWNER, verify origin,
fetch once, check exact main/carrier and tracked source, no destructive
cleanup/stash/reset. Run each dependent step only after its prerequisite passes.

    OWNER=/workspace/nvidia-transcribe
    BASE=86d2630d5ef33d274d8dd1451e18e20add1bbe6a
    TARGET=3ad948410d042d87423e310bc44c9b76c47388b5
    TREE=fba620887c7a91af2003dc61b9ade133bd0d142c
    PY="$OWNER/.venv/bin/python"
    STUDIOPY="$OWNER/.venv-studio/bin/python"
    UNIT=nemovox-studio.service
    cd "$OWNER"
    git remote get-url origin
    git fetch origin main issue/93
    test "$(git rev-parse origin/main)" = "$TARGET"
    test "$(git rev-parse origin/issue/93)" = "$CARRIER"
    test "$(git rev-parse "$CARRIER^{tree}")" = "$CARRIER_TREE"
    test "$(git rev-parse "$CARRIER:.handoff/issue-93/deploy-main.md")" = "$INSTRUCTION_BLOB"
    test "$(git rev-parse "$TARGET^{tree}")" = "$TREE"
    test "$(git rev-parse "$TARGET^")" = "$BASE"
    git diff --name-status "$TARGET" "$CARRIER"
    git status --porcelain=v1 --untracked-files=all
    git diff --exit-code
    git diff --cached --exit-code
    gh run view 49423377268 --repo fvanevski/nemovox --json headSha,status,conclusion,event,jobs
    umask 077
    RUN=$(mktemp -d /workspace/nemovox-93-deploy.XXXXXXXX)
    mkdir -m 700 "$RUN/host-private" "$RUN/evidence"
    git -C "$OWNER" worktree add --detach "$RUN/candidate" "$TARGET"
    WT="$RUN/candidate"

Require carrier differs from TARGET tree by just deploy-main.md. Authenticate
actual prior installed BASE (or already exact TARGET with proven preimage),
unit/worker identity and actual checkout, no untracked collisions. Preserve
legitimate untracked files. Never rewind a clean already-target checkout.
Record actual branch/detached state and rollback source, original dist and
unit/environment identities, actual CLI and Studio Python imports.

    systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID -p InvocationID -p ExecMainStartTimestampMonotonic -p FragmentPath -p DropInPaths -p WorkingDirectory -p ExecStart
    ss -H -ltnp 'sport = :8765'
    ss -H -ltnp 'sport = :18082'
    nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv

Use actual service effective environment read from /proc/<PID>/environ,
privately NUL-delimited, Python subprocess env dict never shell-eval.
Resolve actual StudioConfig.from_env, NEMOVOX_CLI_PYTHON,
NEMOVOX_MODEL_RESOURCES, NEMOVOX_LIFECYCLE_CONFIG, job/upload/export roots
and model lease/journal using canonical current functions. Hash config,
unit/drop-in, interpreter/dependency/import and stable relevant effective
env identities pre/post. Record all changed env variable names classified
as invocation-specific or configuration drift, without raw env values.
Do not repeat #92's missing old-environment snapshot. Expected accepted
registry SHA256 16ed15f793c44070459ba8bd9afa07fd5ca0cfba49115585d8e268b7642eff30;
Qwen4 observed runtime identity 79b1abd6ec4c35db401434b2c56b0dc35867e42445eb705211fd4a53760c96d9;
pack 7bc003cc38e087cd948caba1e297236577c14c076fbd853503aee3589530c072.
Prior W1 scoped host integrity remains accepted; no repeated bulk integrity
campaign or hardware investigation. Use canonical runtime admission, not
arbitrary new permanent pins. Inspect actual MT assets/role binding and
dependency evidence; unexpected relevant drift is BLOCKED, not authority
to downgrade/replace. Do not stop unrelated GPU workloads or probe resident
8001/Hindsight/LiteLLM. Need actual stage capacity, prior Qwen minimum 27000
MiB free. Require idle all on-disk job records, no queued/running jobs,
actual nonblocking canonical lease admission and absent current selected
journal while lease held, no owned model workers/listener 18082. Do not
clear historical failed-job markers or unknown attempts. Recheck immediately
before stop and submission. Operator must not submit concurrent jobs.

Freeze complete prospective preimage maps using prior D1 method: all existing
job records/files (including failed/terminal/pending), uploads, original
receipted export destinations including absent ones, actual app-owned exports
under admitted roots, config files and old served assets. Stable opaque keys,
size/hash/presence, no symlink traversal or unrelated scan. Record private
mapping and both screened maps with actual times and completeness. Preserve
previous W1-W5 scratch/worktree and archive, and prior #92/other jobs.
Uncaptured required preservation preimage blocks activation. Prior historical
raw artifacts absent already: disclose, do not reconstruct. Verify prior
accepted archive if available; use original exact fixture member, not an
outcome-selected substitute. No changes to original source outputs.
Build exact TARGET frontend in WT, not active owner, and verify full dist
inventory and actual import identities under effective service environment.

    cd "$WT/web"
    node --version
    npm --version
    npm ci
    npm run build
    git -C "$WT" diff --exit-code
    git -C "$WT" diff --cached --exit-code

Use locked install only in isolated worktree; no Python install or full tests.
Stage verified dist as fresh same-filesystem sibling of live dist, preserve
old assets via unique backup and byte/mode commitments. Actual previous
served bytes must match old dist. If exact candidate bytes already installed,
retain them. Compare candidate imports from both existing interpreters:
from WT with PYTHONPATH="$WT/src:$WT" and actual service environment,
PYTHONDONTWRITEBYTECODE=1, verify nvidia_transcribe, adaptive_semantics,
studio_api, scripts.native_cost_receipt resolve within WT. Do not start
another Studio worker. Record exact command/exit and import path commitments.

## D2 — reversible actual activation

Only after D1 passed, immediate idle/preservation checks, approved target
still main, source clean, no conflicting owner:
    cd "$OWNER"
    systemctl --user stop "$UNIT"
    systemctl --user show "$UNIT" -p ActiveState -p MainPID
    # verify old PID/listener gone before mutation
    git merge --ff-only "$TARGET"
    git rev-parse HEAD 'HEAD^{tree}'
    # promote verified staged frontend dist as described above
    systemctl --user start "$UNIT"
    systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID -p InvocationID -p ExecMainStartTimestampMonotonic -p WorkingDirectory -p ExecStart
    curl -fsS http://127.0.0.1:8765/api/health

Conditional commands: if clean accepted detached BASE, use git switch --detach
"$TARGET" instead of merge. If already TARGET do not redo source transition.
Promote staged dist via same-filesystem rename of old to unique backup, then
staged to live; verify all expected bytes and actual ownership. Never delete
backup. No config or unit changes, no daemon-reload. Bounded readiness 60s,
fresh actual invocation/PID/start, loopback listener, cwd/exe/argv and actual
effective imports from installed OWNER source in both interpreters. Prove
stable configuration and model identities. GET / and all referenced served
assets against verified dist, including actual new Adaptive semantic
assistance frontend code. GET /api/health, /api/resource-status,
/api/translation-backends without acquiring any model. Use browser if
already available; don't install one or claim DOM observation absent.
If pre-submission activation fails, only while positively idle, restore
authenticated previous source via detached BASE (no branch rewind), previous
dist from backup and same unchanged config; restart same idle unit and
verify old health/bytes. Retain failed state. No repeated activation to
manufacture a pass. If an active/unknown job exists, no rollback/stop.
A witness failure after activation is evidence for Central, not authority
for automatic rollback or new inference.

## D3 — one fresh public Studio job, actual installed CLI and offline child

Use exposed authored six-owner French input from accepted W1-W5. This is
deployment transport/consumer confirmation, NOT new blinded quality research.
If original archive missing, use exact retained fixture file after hash check;
if neither present, BLOCKED before submission, do not reconstruct it from
memory. Materialize one fresh fixture under admitted OWNER/outputs:
    PRIOR=/workspace/nemovox-93-c3-witness.5n03Eh/nemovox-93-c3-witness-evidence.tar.gz
    FIXTURE=$(mktemp -d "$OWNER/outputs/nemovox-93-activation.XXXXXXXX")
    # after authenticating archive:
    tar -xOf "$PRIOR" evidence/authored-recording.json > "$FIXTURE/recording.contract.json"
    sha256sum "$FIXTURE/recording.contract.json"

Require fixture SHA256 cf5764b8803735caf3d4b75bd0fc4c4ed98de0de4768cd103cc147accad62b87.
Validate via validate_moss_contract and exact six authored source owners.
Preserve source fixture and prior archive. No real audio, source quality or
supplementary evidence acquisition needed; explicitly off for no-media input.
Use actual allowed export directory under existing approved export roots,
prefer OWNER/outputs/exports if admitted. Reserve new empty unique directory
there, never overwrite old exports. The following JSON is fixed in substance
(absolute fixture/export paths supplied after validation). Omit adaptive_semantics
and semantic_processing entirely; normal public defaults must supply auto.
No experimental JSON or internal mechanism switches. Freeze and hash request
before POST. Actual ordinary specialist balanced bilingual with fixed render
settings (same as W1-W5):
    {"source":{"kind":"contract","value":"ACTUAL_FIXTURE/recording.contract.json"},"task":"subtitles","options":{"source_language":"fr","target_language":"en","translator":"specialist","translation_review":"balanced","style":"natural","source_quality":"off","review_evidence":"off","review_context":"bilingual","review_evidence_per_batch":0,"formats":["srt","ass"],"ass_layout":"standard","max_chars":42,"max_lines":2,"min_display":1.2,"max_display":6.5,"target_cps":18.0},"export":{"destination":"ACTUAL_NEW_ADMITTED_DIRECTORY","artifacts":["recording_contract","translated_contract","subtitle_metadata","srt","ass"]}}

Validate installed Options default/explicit off, JobRequest and actual CLI
parser auto/off mapping using fresh installed interpreters, no inference.
Only this actual job exercises ordinary native behavior, no separate native
force-off job. Reuse accepted deterministic no-op/advanced/force-off and W4
zero-inference evidence; prove actual offline child below. Check existing
advanced option dependencies with canonical validators, not artificial native
fault injection. No blanket new suite. Start bounded private monitor before
submission to capture actual child PID/start/exe/cwd/argv digest and relevant
args, parent fresh Studio invocation, effective environment/config/lease/
GPU observations; no raw secrets or process command line dump in evidence.
Use actual source under OWNER. One submission:
    curl -sS -o "$RUN/host-private/submit.json" -w '%{http_code}\n' -H 'X-Nemovox-Request: 1' -H 'Content-Type: application/json' --data-binary @"$RUN/host-private/witness-request.json" http://127.0.0.1:8765/api/jobs

HTTP202, actual job ID, observe GET /api/jobs/{id} plus disk job.json and
child status. If ambiguous reconcile durable state, never repost blindly.
Observe up to 900s; if active return PARTIAL with preserved live identity,
no forced cancellation. Normal bounded canonical MT fallback/owned review
only; no extra model requests or additional job. Operational envelope:
six source occurrences, <=16 observed physical native requests,
<=180000 known work tokens, <=420s native wall, <=900s elapsed.
These are post-observation acceptance bounds, NOT a claim of a new runtime
dispatch limiter in Studio. Retain existing production stage/attempt
limits and unknown-outcome guard; no instrumentation of live service or
unsafe termination. If an error or limit exceeded, preserve actual outcome.
Require completed job and ordinary review, >=1 settled native terminal,
no unadmitted errors or unresolved new intents. Observe actual auto policy
adaptive-semantic-admission/v1 and actual affected plans/bypass. Positive
activation where eligible, no quota; if pressure absent report actual bypass
and reuse earlier accepted positive W2. No need to select shorter text or
exercise P2/practical/continuity. Preserve all previous negative findings.
Actual source/MT/owner/timing integrity, no newly introduced material semantic
or protected physical defects; assess six actual allocations against source,
not independent treatment-effect measurement. Don't require identical new
translations to earlier witness. Record actual primary/selected/proposed
visible text (authored only), actual physical inventory and before/after
CPS where canonical primary render needed to assess material pressure
regression. Use existing canonical primary_rows/render_subtitles and
pressure_delivery.physical_snapshot; no native inference in audit.
Use existing native receipt/cost reducers, include all actual physical
attempts including failures/recoveries if observed, distinguish unavailable
cost, never infer zero. Reconcile unique session/client/request identities,
actual observed runtime, auth/release/GPU and journal. No raw native reasoning
or credentials in evidence.

Actual canonical validation from OWNER with effective env:
    PYTHONPATH="$OWNER/src:$OWNER" PYTHONDONTWRITEBYTECODE=1 "$PY" - "$JOBROOT" <<'PY'
    import json,sys
    from pathlib import Path
    from nvidia_transcribe.studio_review import selected_snapshot,validate_physical_delivery,sha,review_page
    root=Path(sys.argv[1])
    raw,c=selected_snapshot(root)
    r=validate_physical_delivery(root,raw,c)
    cp=json.loads((root/"output/translation-review.checkpoint.json").read_bytes())
    page=review_page(c,cp,offset=0,limit=50)
    print(json.dumps({"contract_sha256":sha(raw),"review_status":c["translation_review"]["status"],
       "adaptive_semantics":c["translation_review"]["adaptive_semantics"],
       "formats":{k:{z:v[z] for z in ("state","event_count","sha256")} for k,v in r["formats"].items()},
       "review_page":page},ensure_ascii=False))
    PY

Retain output privately; screen only authored visible projections and scalar
commitments. Validate actual source/owner via connected_units.observation,
canonical source/MT validation and checkpoint replay, compare source to
frozen six rows, report native and physical receipts. API GET preview,
review?limit=1 and receipt-bound pagination where supported, artifacts,
exports, actual download bytes for each listed artifact and selected exports
(source path, actual destination bytes and SHA256). Require saved/already_saved
as intended, exact five requested exports and no previous overwrite. Verify
stale receipt409 and raw checkpoint404, not just API status flag. Do not
request raw checkpoint download or disclose any prior private dialogue.

One offline Studio child after parent complete:
    {"contract_sha256":"ACTUAL_SELECTED_PARENT_SHA256","options":{"formats":["srt","ass"],"ass_layout":"standard","max_chars":42,"max_lines":2,"min_display":1.2,"max_display":6.5,"target_cps":18.0}}

POST /api/jobs/{id}/rerender exactly once with X-Nemovox-Request: 1 and
Content-Type: application/json, frozen request. No export for child.
Before child capture all parent file hashes, actual idle lease/journal/unit
state. Observe actual child CLI --re-render process and stage events, no ASR,
MT, review, evidence or model acquisition. Poll 120s, no replay. Use
verify_offline_delivery(child_root,child_record["rerender"],
child_record["request"]["options"]["formats"]) and actual API artifact/preview
bytes; selected contract matches, parent unchanged. Compare ASS/SRT physical
bytes and lineage, allow only explained nonsemantic metadata differences
(e.g. ASS title), no changed owner/text/timing. Actual no new native intent,
terminal or owned resource acquisition during offline child; absence of
sample alone not proof, use CLI stages and receipt/lease/unit evidence.
Retain exact original W4 instrumented refusal evidence for unchanged code.

## D4 — release and preservation

Repeat D1 maps (same algorithm/key inventory) and compare all original
hash/size/presence; only new fixture, new job/child, new exported files and
authorized source/frontend pair/process changes expected. Preserve original
job output files, historical journals, prior accepted scratch/archives.
Final source/tree/main, actual PID/start/invocation, stable relevant effective
env and unchanged config bytes, installed/served dist hashes, actual
runtime and release, idle lease/current journal absent and owned worker/
listener absent. No unrelated service change. Leave old assets and private
rollback material retained. No local issue or remote write.
If blocker arises retain independent safe observations; do not repeat job
or activation. Central adjudicates material defects and residuals.

## D5 — one private evidence handback

D1 admission.json and complete prospective before maps: source/ref/tree/
CI/carrier and prior installed proof; unit/process/import, runtime/registry,
dependency/environment comparison commitments; idle/capacity; fixture
and old/candidate dist manifests; actual build commands/exits.
D2 activation.json: actual conditional transition/rollback receipts, old/new
PID/start/invocation, actual cwd/exe/import/argv, stable effective env
comparison, fresh health/status/resource routes, installed vs served asset
hashes. Prove actual changed frontend and public controls.
D3 witness.json, actual screened request/receipt/API results and authored
source/primary/selected visible allocations and actual ASS/SRT, canonical
review-page/physical/export joins, actual native ledger incl cost/errors/
unique terminal identities/lifecycle release, scope and applicability/
bypass/gain/regression disposition, ordinary effective auto and installed
off/default controls. Offline child receipt/actual stage/identity/output
comparison/no new inference and original parent file hash map.
D4 preservation.json and original before/after maps, actual differences/new
files/exports, config/dist/other service evidence, old archives if present,
actual end-state and no unresolved new attempt. Distinct source/activation/
public exercise/acceptance statuses.
D5 manifest.json and friction.yaml. Actual command receipts and private
archive of screened files, exact relative safe regular members, sizes/hash
and criterion association, manifest and archive SHA256/size, independent
tar readback. Keep raw env/config, private media/dialogue, credentials,
native logs/reasoning/checkpoints, private paths and original backups
host-only. Include authored fixture/visible text only. Archive
"$RUN/nemovox-93-deploy-private.tar.gz" mode0600, attach in conversation.
Do not publish private evidence to GitHub. Return actual job IDs, source
and consumer identities, actual terminal status PASS_EVIDENCE/PARTIAL/
FAIL/BLOCKED/STALE with limitations, omissions and rollback state.
No source, fixture, gate, remote mutation or issue closure by host.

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

Final Central decision: D1-D5 acceptance separate from successful deploy.
No automatic closure. Retain original C2/C2R/CSU failures, no demonstrated
selected compression gain, unexercised live P2/practical/continuity classes,
advanced-only full catalog/reconciliation/smoothing/preferred variants and
prior reducer defect. Generalized utility and acoustic truth not established.
Host root cause/binary source provenance remain unverified. Explicit operator
acceptance of material residuals required before #93 close; independently
reconcile #91/#92 and final mechanism matrix before #90 close. No repeated
historical campaign to eliminate accepted residuals.

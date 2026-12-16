# Issue #97 — merged-main deployment and fresh ordinary Studio acceptance

Central has formally approved and squash-merged PR #100 with operator authorization.
Deploy only the exact merged main below, never the instruction carrier. This is
one consolidated host-bound deployment and fresh public application witness,
not another empirical comparison, semantic refinement or host-integrity campaign.
Central retains source remediation, independent assessment and final closure.

## Authority and exact identities

OWNER=/workspace/nvidia-transcribe
TARGET=37493b3abc88fbe903404e148802a6dc86096f5d
TREE=e9b7f02675acb220f8b92e0e3e0c84749b9c8270
BASE=3ad948410d042d87423e310bc44c9b76c47388b5
BASE_TREE=fba620887c7a91af2003dc61b9ade133bd0d142c
REVIEWED=992ad67b53c9f227b8db0b68d34c25f7a7fab3fb
REVIEW_ID=6362677686
PR_VERIFY=49681473332
MAIN_VERIFY=49682940934

Reviewed tree equals TARGET tree; sole TARGET parent BASE. Trusted push Verify
attempt 1 completed successfully: 1218 backend/Studio tests, 16 frontend tests,
import/compile and build. Backend normalized log SHA256
a5493cdfbf1caa05b11e308e31cecd7d74701cf2b4caeec5ef0ec7e0f9466145;
frontend 046d3f34dafce17974bc4ede498ef17d28a2093d3b6a43f9b6cc91b536d657b0.
PR-only delta check passed on reviewed identical tree; skipped as designed on
push. Workflow blob ad4761914b95b86127642a09afe70cf16cc4b16a unchanged.
Final Codex no findings, original overlay conversation resolved. #96/#97/#98/#99
open. No new PR or tracker mutation.

Read exact TARGET AGENTS.md, docs/ISSUE_97_INTEGRATION.md,
docs/model-resources/CONFIGURATION.md and LIFECYCLE.md, current Studio and
physical receipt consumers. Prior accepted #93 deployment mechanics:
3834295022f78659e28ecea8c818844b28df8be0:.handoff/issue-93/deploy-main.md
(blob 5bf602a8fef5af0e79a76745c6637cc7a5aec5fd).
Apply its actual app-owned preservation, environment, idle lease, frontend
build, activation and public evidence methods only. The present contract
supersedes all prior targets, runtime pins, witness and closure instructions.
Prior #93 accepted deployment receipt: issue #93 comment 7718511613.
Slice 5 accepted native source 44841714b3d915a769b70fa2c6bd766f4a52bdc0,
carrier 4682e881e6a4a00ad647e63faf9679cd347896b8, archive
ecbf265a4d4ea94c2b66023daa1eb12d3313882e3b9bd253aa22d62b30093ab4.
Preserve original negative and positive evidence. Do not repeat Slice 5 or
any prior research. No dependency, runtime, model, registry, service-unit or
system tuning. No routine full-checkpoint hash. No user data deletion,
unrelated service stop, model download, new ASR, reference acquisition,
natural-case selection, source/test/fixture changes or inference replay.

## D1 — authenticate, freeze preservation preimage, build exact target

Antigravity Build-equivalent or Codex CLI standing interchangeability;
native Bash. Record literal command/exit logs privately. Kickoff supplies
CARRIER, CARRIER_TREE and INSTRUCTION_BLOB. Operator must leave Studio idle
and not submit concurrent jobs. All preparation performed by agent.

```bash
set -euo pipefail
umask 077
OWNER=/workspace/nvidia-transcribe
BASE=3ad948410d042d87423e310bc44c9b76c47388b5
TARGET=37493b3abc88fbe903404e148802a6dc86096f5d
TREE=e9b7f02675acb220f8b92e0e3e0c84749b9c8270
PY="$OWNER/.venv/bin/python"
STUDIOPY="$OWNER/.venv-studio/bin/python"
UNIT=nemovox-studio.service
cd "$OWNER"
git remote get-url origin
git fetch --no-tags origin main issue/97
test "$(git rev-parse origin/main)" = "$TARGET"
test "$(git rev-parse origin/issue/97)" = "$CARRIER"
test "$(git rev-parse "$CARRIER^{tree}")" = "$CARRIER_TREE"
test "$(git rev-parse "$CARRIER:.handoff/issue-97/deploy-main.md")" = "$INSTRUCTION_BLOB"
test "$(git rev-parse "$TARGET^{tree}")" = "$TREE"
test "$(git rev-parse "$TARGET^")" = "$BASE"
git diff --name-status "$TARGET" "$CARRIER"
git status --porcelain=v1 --untracked-files=all
git diff --exit-code
git diff --cached --exit-code
gh run view 49682940934 --repo fvanevski/nemovox --json headSha,status,conclusion,event,jobs
RUN=$(mktemp -d /workspace/nemovox-97-deploy.XXXXXXXX)
mkdir -m 700 "$RUN/host-private" "$RUN/evidence" "$RUN/tmp"
export TMPDIR="$RUN/tmp"
git worktree add --detach "$RUN/candidate" "$TARGET"
WT="$RUN/candidate"
systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID -p InvocationID -p ExecMainStartTimestampMonotonic -p FragmentPath -p DropInPaths -p WorkingDirectory -p ExecStart
ss -H -ltnp 'sport = :8765'
ss -H -ltnp 'sport = :18082'
nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
```

Verify exact direct tree diff TARGET..CARRIER has only added deploy-main.md.
Do not use three-dot ancestry comparison against squash main. Require origin
fvanevski/nemovox and actual installed prior BASE clean or already exact
TARGET with authenticated prior deployment/preimage; preserve untracked user
files, refuse collisions or unexplained tracked/deployed drift. No reset,
stash, clean or branch rewind. Verify real existing unit/CLI/Studio interpreter
paths, old served assets and effective process source identity. If already
advanced do not rewind to manufacture a transition. Actual environment from
/proc/<PID>/environ, private NUL-delimited dict, never shell-eval or publish
raw values. Resolve canonical StudioConfig.from_env, NEMOVOX_CLI_PYTHON,
registry/lifecycle config and actual job/upload/export roots. Compare stable
relevant env, unit/drop-in/config and interpreter/dependency commitments to
accepted prior deployment where available; record any actual differences.
Expected unchanged registry SHA256
16ed15f793c44070459ba8bd9afa07fd5ca0cfba49115585d8e268b7642eff30.
Last accepted Slice 5 runtime installation identity
c7249eb977fd92c92365dd0421b662df0004d4b73894692e2fa8c14dd8534913
is historical, not a new permanent pin. Admit actual current installation
with TARGET Qwen4Snapshot.observe/check(source=True)/receipt, two consistent
observations, exact canonical resource resolution and engine/config identity.
Require ninfer_qwen4_installation/v4, checkpoint resolved_path_and_stat/v1,
content_verification=not_performed, no checkpoint sha256. Preserve actual
prior/current comparison, distinguish authorized between-campaign rolling
installation from unexpected drift or within-admission mismatch. No arbitrary
runtime replacement or repeated sampling for favorable admission. Actual
binary-source and loaded weight attestation remain unverified; no hash of
checkpoint payload for admission. Verify actual MT assets/role/interpreters,
no implicit downloads. Capacity via canonical stage minima (previous Qwen
minimum 27000 MiB free); unrelated workloads may coexist. Require every
on-disk job record idle, canonical ModelLifecycle lock nonblocking exclusive
acquisition with owner-only regular file and O_NOFOLLOW, selected_journal
absent while held, no owned process/listener on 18082. Inspect actual selected
lock/config from effective env; release lease before ordinary acquisition.
No probe of resident 8001/Hindsight/LiteLLM, no clearing unknown intents.
Recheck idle and capacity at stop and submission.

Freeze complete preimage maps of app-owned existing job/upload artifacts
(including prior failed and unknown markers), existing receipted export
destinations/absent entries and actual exports in admitted roots, private
config files, prior served/installed dist. Use original paths privately,
stable opaque keys, exact sizes/hashes/presence, no symlink traversal or
unrelated data scan. Record completeness/time and preserve prior qualification
archives and scratch; if an expected historical artifact already missing,
report separately and do not regenerate. Uncaptured required preservation
preimage blocks activation. Capture original service PID/invocation/start,
argv/cwd/exe and env commitments. No raw secret/config dumps.

Build locked frontend in isolated TARGET worktree, not active owner.
Do not install or upgrade Python dependencies; reuse actual installed
interpreters. Verify imports from candidate under effective service env,
PYTHONDONTWRITEBYTECODE=1, both interpreters as applicable:
nvidia_transcribe, physical_authority, allocation_physics, studio_api and
scripts.native_cost_receipt. Do not start competing Studio. Read actual
service PATH/FFmpeg resolution: /usr/bin/ffmpeg and ffprobe n9.1 were
qualified for host tests, prior /usr/local/bin failures documented.
If existing Studio runtime resolves broken binaries, do not edit persistent
PATH or unit silently; record discrepancy and stop affected activation.
Use /usr/bin ahead of PATH for isolated agent tooling where needed.
No repeat full deterministic suite.

```bash
cd "$WT/web"
node --version
npm --version
npm ci --offline
npm run build
git -C "$WT" diff --exit-code
git -C "$WT" diff --cached --exit-code
```

If cached lockfile dependencies absent, ordinary npm ci in isolated WT/web
authorized; preserve original failure and corrected shape. No global
toolchain install. Stage complete verified dist on same filesystem next to
live dist, prove full inventory and modes/bytes, old served bytes match
original dist. Retain unique old dist rollback backup. If identical already
installed, retain. Freeze actual D1 admission receipt before mutation.

## D2 — reversible source and frontend activation

After D1 passes, immediately recheck main target, tracked cleanliness,
idle ownership/lease and no user job. Stop only existing idle Studio.
Prove old PID/listener gone. For clean main at BASE, fast-forward only;
if admitted detached BASE, switch --detach TARGET. If already TARGET,
skip source transition. Commands below conditional, not unconditional
transaction.

```bash
cd "$OWNER"
systemctl --user stop "$UNIT"
systemctl --user show "$UNIT" -p ActiveState -p MainPID
# Only with verified clean BASE branch and stopped consumer:
git merge --ff-only "$TARGET"
git rev-parse HEAD 'HEAD^{tree}'
# Promote verified staged frontend by same-filesystem rename as specified.
systemctl --user start "$UNIT"
systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID -p InvocationID -p ExecMainStartTimestampMonotonic -p WorkingDirectory -p ExecStart
curl -fsS http://127.0.0.1:8765/api/health
```

For non-main branch or unknown previous source, stop rather than update
unrelated branch. Promote dist via rename old to unique backup then staged
to live, verify installed full inventory. Never delete backup. No daemon
reload or unit/config change. Bound readiness to 60s. Prove actual fresh
Studio process invocation, start/PID and loopback listener, effective source
and interpreter paths, stable configuration/environment, actual loaded
consumer from OWNER. GET / and all referenced entrypoint assets with byte
matches to target dist; GET /api/health, /api/resource-status,
/api/translation-backends without acquiring models. Prove the actual
changed review UI is served; DOM only if browser already available.
If pre-submission activation fails, only while positively idle restore
authenticated previous installed source by detached BASE (no branch rewind)
and previous dist, restart same unit and verify prior health. Preserve
failed state and rollback receipt. No automatic rollback across active or
unknown ownership. A post-submission failure is Central evidence, not
authorization to repeat or undo a running job. Distinguish actual
DEPLOYED and FRESH_PROCESS_ACCEPTED evidence. Do not mark activation from
source checkout alone.

## D3 — one bounded ordinary public Studio parent and one offline child

Use exact previously exposed authored six-occurrence French recording
fixture from accepted #93 W1-W5. This is transport/ordinary integration
qualification, not a new independent semantic benchmark. Authenticate
original archive before extraction, exact unique regular member and
manifest commitment, and fixture SHA256 before submitting:

```bash
PRIOR=/workspace/nemovox-93-c3-witness.5n03Eh/nemovox-93-c3-witness-evidence.tar.gz
test "$(sha256sum "$PRIOR" | cut -d' ' -f1)" = f8f4de523cd0ebfbc516a77461e45f4e329b02eff601604531b41213081e5104
FIXTURE=$(mktemp -d "$OWNER/outputs/nemovox-97-activation.XXXXXXXX")
tar -xOf "$PRIOR" evidence/authored-recording.json > "$FIXTURE/recording.contract.json"
test "$(sha256sum "$FIXTURE/recording.contract.json" | cut -d' ' -f1)" = cf5764b8803735caf3d4b75bd0fc4c4ed98de0de4768cd103cc147accad62b87
```

Archive manifest SHA256 cd5792be2c9a7a884cda25d8afe750d5b18805bb11b44d3093b0df3e744dcd48.
If archive unavailable, recover only exact authenticated original fixture
with above digest (record alternate path/commitment); no reconstruction
from memory or replacement specimen. Validate canonical native recording
contract and original six source owners, no source rewriting. Fixed standard
ASS layout admits authored text-only geometry; no audio/caption acquisition
or source recovery in this no-media witness. Actual specialist MT and
ordinary owned Qwen4 review required. Use a fresh empty unique export
directory under existing admitted roots, prefer OWNER/outputs/exports if
admitted. Freeze request before POST; actual absolute fixture and export
paths substituted only. Omit adaptive_semantics, semantic_processing,
schedule_aware_dwell and constituent_srt_lines to exercise ordinary defaults.

```json
{"source":{"kind":"contract","value":"ACTUAL_FIXTURE/recording.contract.json"},"task":"subtitles","options":{"source_language":"fr","target_language":"en","translator":"specialist","translation_review":"balanced","style":"natural","source_quality":"off","review_evidence":"off","review_context":"bilingual","review_evidence_per_batch":0,"formats":["srt","ass"],"ass_layout":"standard","max_chars":42,"max_lines":2,"min_display":1.2,"max_display":6.5,"target_cps":18.0},"export":{"destination":"ACTUAL_NEW_ADMITTED_DIRECTORY","artifacts":["recording_contract","translated_contract","subtitle_metadata","srt","ass"]}}
```

Validate installed public Options/JobRequest default and explicit off,
CLI parser effective auto/off, advanced precedence, dual-format/dwell
admission without a second native job or mock-driven live execution.
Use prior exact-main regressions for advanced, ineligible, unknown and
overlay cases. Before submission recheck idle, actual current source and
capacity, preserve actual current installation observation and prior logs.
Start bounded host-private monitor before POST: new Studio invocation,
actual child PID/start/exe/cwd/argv digest and relevant flags, selected
owned stages/leases/GPU and terminal observations; never expose secrets.
One submission, actual HTTP202 and job ID:

```bash
curl -sS -o "$RUN/host-private/submit.json" -w '%{http_code}\n' -H 'X-Nemovox-Request: 1' -H 'Content-Type: application/json' --data-binary @"$RUN/host-private/witness-request.json" http://127.0.0.1:8765/api/jobs
```

On ambiguous response reconcile durable job state, no repost. Observe GET
/api/jobs/{id} and on-disk job.json through terminal, max observation
900s; if still active return PARTIAL with live identity, do not terminate
or resubmit. Existing canonical stage/attempt bounds remain binding.
Prospective observation envelope for six owners: <=16 actual native
physical requests, <=180000 known work tokens, <=420s native wall,
<=900s elapsed. This is an acceptance bound, not a new Studio dispatch
limiter; no unsafe interrupt to enforce. Preserve limit excursions, actual
invalid/recovery/terminal evidence and all unknown attempts. At least one
settled native review terminal, actual completed ordinary review under
mt_postedit_native_material_narrative_review_v7 and current v4 installation
identity, no unresolved new native intent, no unadmitted error/salvage.
Capture all actual owned MT/review stage identities, cost and release.
No alternative model route or repeated proposal to obtain favorable results.

Inspect actual default adaptive_semantics plan, pressure budgets,
physical_context_sha256, physical_preview_execution, typed adequacy,
selection_authority and final physical_reconciliation/check where present.
Validate actual complete source/MT and atomic ownership, original primary,
proposed and selected allocations, contextual communicative adequacy
(no unsupported consequential regression), actual canonical dual-format
inventory, protected timing and neighbor effects. Distinguish admitted
physical context, severe eligible owner, actual measured opportunity,
model positive adequacy, protected preference and final retained or
withdrawn delivery. If eligible measured/unavailable contrast supplied,
v7 typed response and exclusive authority must bind; if selected measured
preference retained, actual rendered check must be verified, reconstruct
sequential geometry chain and compare actual emitted bytes/lineage. If no
eligible/protected gain, report actual reason and ordinary bypass, not
failure merely for zero shorter selections. No required new physical gain
quota; Slice 5 positive native/delivered evidence remains applicable to
unchanged producers. If actual eligibility exists but route failed to admit
or protect it, report failure. No general quality or natural-family claim.
Use canonical primary rendering in disposable scratch if needed for
meaningful paired reading-pressure assessment; no extra inference.
Use canonical cost reducers and actual receipts; count all attempts,
unique native/client/session IDs, unknown separately, no invented zero.
No review reasoning or raw credentials in returned evidence.

Canonical validation using actual installed OWNER interpreter/effective env:

```bash
PYTHONPATH="$OWNER/src:$OWNER" PYTHONDONTWRITEBYTECODE=1 "$PY" - "$JOBROOT" <<'PY'
import json, sys
from pathlib import Path
from nvidia_transcribe.studio_review import selected_snapshot, validate_physical_delivery, sha, review_page
root = Path(sys.argv[1])
raw, contract = selected_snapshot(root)
delivery = validate_physical_delivery(root, raw, contract)
cp = json.loads((root / "output/translation-review.checkpoint.json").read_bytes())
page = review_page(contract, cp, offset=0, limit=50)
report = contract["translation_review"]
print(json.dumps({"contract_sha256": sha(raw), "review_status": report["status"],
    "adaptive_semantics": report.get("adaptive_semantics"),
    "physical_preview_execution": report.get("physical_preview_execution"),
    "physical_reconciliation": report.get("physical_reconciliation"),
    "formats": {k:{z:v[z] for z in ("state","event_count","sha256")} for k,v in delivery["formats"].items()},
    "review_page": page}, ensure_ascii=False))
PY
```

Keep output privately. Reconcile selected_snapshot, review_page, canonical
source/MT validation, actual connected owner membership and actual rendered
lineage with frozen source. Retain authored visible alternatives/source,
actual emitted ASS/SRT, physical proof/receipt and scalar native accounting.
Public GET preview, review?limit=1, receipt-bound next page, invalid/stale
receipt409, raw checkpoint404, artifacts, actual listed download bytes and
exports; exact five requested exports with actual destination hashes and no
overwrite. Compare public API projection to canonical validator, not only
status flags. No raw checkpoint exposure. Review data must differentiate
model choice and final selected disposition. Record actual no-op/off/advanced
controls from installed parser and trusted deterministic evidence; no new
off job. Historical no-gain and adverse results remain negative.

One inference-free public offline child after parent completed and idle.
Choose explicit different render context ass_layout=raised_main (other
settings unchanged), to exercise the changed-context consumer boundary,
not to improve or change selected English. Freeze request with actual
parent selected contract SHA256:
```json
{"contract_sha256":"ACTUAL_SELECTED_PARENT_SHA256","options":{"formats":["srt","ass"],"ass_layout":"raised_main","max_chars":42,"max_lines":2,"min_display":1.2,"max_display":6.5,"target_cps":18.0}}
```
Capture parent all-file map before child, idle lease/journal state, and
POST once to /api/jobs/{id}/rerender with same header and JSON method.
No child export, no replay; observe up to 120s and preserve live identity
if not terminal. Actual installed CLI --re-render, no ASR, MT, review,
evidence or model acquisition; use actual stages, no new native journal/
terminal and owned resource observations, not absence of one GPU sample.
Use verify_offline_delivery(child_root,child_record["rerender"],
child_record["request"]["options"]["formats"]) and public preview/artifact
bytes. Require selected contract identity unchanged, all parent files
unchanged, actual effective owner/text/source and render lineage valid.
Do not demand byte-identical ASS across changed layout. If retained measured
preference exists, require bound changed-context offline receipt and
not_requalified_different_render_context, not a renewed gain claim.
If no retained preference, expect no_retained_preference when a receipt
exists, otherwise no measured receipt. Verify actual metadata, not invented
status. Explicit operator viewing overlay path already deterministic qualified;
do not add a third job. This child qualifies the offline consumer, not
native continuation or independent new physical qualification.

## D4 — final preservation and release

Repeat D1 maps using exact same keys and method, compare every original
file size/hash/presence. New fixture/job/child and five exports may be
added; originals, prior unknown markers and archives must remain intact.
Record actual old/new configuration/env and installed/served dist, exact
source/tree and origin/main, fresh final healthy service identity,
canonical idle lease and absent current selected journal/owned worker/
listener, actual MT/Qwen4 release and GPU capacity. Device-wide unrelated
memory changes are not equivalent to owned release. No unrelated service
mutation, no new unresolved native attempt. Preserve prior accepted rollback
source and old dist; no cleanup of user data or backups. No local GitHub
mutation or issue closure. If a blocker occurs keep independent safe evidence;
no repeat job, reselection or activation to manufacture success.

## D5 — one private authenticated handback

Evidence matrix (exact source identity on every relevant receipt):
D1 admission.json, before maps, config/env/unit/interpreter commitments,
target/carrier/main Verify identity, actual prior source and frontend
identity, runtime v4 observations and idle/capacity, fixture/archive
commitments, actual build and complete candidate dist inventory.
D2 activation.json, actual conditional transition/rollback, old/new
PID/start/invocation, installed/served entrypoint bytes commitments,
stable relevant env comparison and actual health/resource responses.
D3 witness.json, frozen authored fixture/request and visible primary/
proposal/selected allocations, actual public parent/child IDs and process
identity, canonical decision/replay/typed authority and actual protected
geometry/reconciliation/proofs where admitted, actual ASS/SRT, review
pagination/stale/checkpoint protection, artifact/download/export joins,
native terminal/cost/attempt/release commitments and bounded recovery
evidence, actual applicability/bypass and source/MT/owner protections.
Child bound offline receipt, changed-context distinction, actual stages and
zero new inference evidence, original parent map and actual emitted bytes.
D4 preservation.json with all before/after commitments, difference inventory,
actual release/healthy final state, rollback retention and limitations.
D5 manifest.json and friction.yaml plus relevant actual sanitized
command/exit and error receipts. Exact safe regular member paths, sizes,
SHA256, criterion and execution identity; private archive mode0600
"$RUN/nemovox-97-deploy-private.tar.gz". Verify all member sizes/hashes,
manifest and archive SHA256 after sealing; return exact path/size/member count/
manifest and archive digests and attach archive privately in conversation.
Keep raw env/config/credentials, private paths and unrelated media/dialogue,
full model/weight files, raw native logs/reasoning and original backups
host-only. Authored six-row visible text permitted in private evidence.
Use necessary bounded private receipt projections and actual emitted bytes;
report any unavailable originals and limitations. No public evidence commit
or additional PR required. Central adjudicates D1-D5 and actual independent
source-relative adequacy, not agent PASS labels alone.

Terminal status PASS_EVIDENCE/PARTIAL/FAIL/BLOCKED/STALE separately for
deployment and fresh operational exercise; report actual source/consumer,
runtime/registry, job and child IDs, actual native count/cost, physical
opportunities, final outcomes, preservation, rollback and all blockers.
Canonical friction ledger, for nonempty events all fields: scenario,
requested_shape, effective_shape, rewrite_provenance
(none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown),
event_kind (pre_execution_rejection|execution_failure|successful_recovery|
guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other),
execution_effect (not_executed|executed_failed|executed_succeeded|
recovered_after_retry|unknown), correction_or_annotation, replacement_shape,
recipe_reference, resource_reference, contract_conflict (yes/no/uncertain),
durable_gap_candidate (yes/no/uncertain). Actual requested/effective
divergence sets COMMANDS_MATCH_HANDOFF=no. Empty form:

```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```

Stop after evidence handback. F01 participant specificity remains unresolved,
F02 indeterminate, independent natural generalization unqualified, actual
full-episode overhead/activation prevalence unestablished. Preserve scoped
host integrity, runtime v4 limitations and earlier failed research. Explicit
operator residual acceptance before #97 closure; separate #96 gate and #98
upstream-policy transfer. Do not infer closure from merge, deployment or
successful smoke. No further experiment.

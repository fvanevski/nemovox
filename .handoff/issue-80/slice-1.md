# #80 slice 1 — guarded physical delivery promotion candidate

Authority: live #80; repository AGENTS.md and validation profile; accepted main
70e8387c740d637087a8520e2104c2af38210986 (tree 658e2397d9a61be8e60013967402288d30fcbd41).
Prior #83 H3 supports isolated schedule-aware dwell, not a production merge or
a direct accepted-main result. #81 Studio metadata serialization is transferred
from the exact two-file delta 1a581ea6bd4d44fafce180c64ba492de4a03d63c..65a73feef3b96f3f7e192124b499a753be63f161.
No prior #80 handback to consume. All prior negative results retain their status.

## Authority and scope

LOCAL_AGENT_HARNESS=codex (Antigravity interchangeable for this ordinary phase)
LOCAL_AGENT_PRIMARY=build (task intent, not an invented OpenCode role)
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
SOURCE_REMOTE_UPDATE=allowed
EVIDENCE_REMOTE_UPDATE=allowed
REMOTE_UPDATE=allowed
EVIDENCE_ROOT=.handoff/issue-80/evidence/slice-1
EVIDENCE_PACKET_REQUIRED=yes

The operator's delivery of the authenticated kickoff is explicit authorization
for all steps, mutations and bounded fixes declared here. Do not seek repeated
confirmation. Mutable surfaces: fresh scratch root, isolated control/candidate
worktrees and dependency installation there, existing issue/80 branch only,
and named evidence root. One consolidated non-force source repair commit at
most, plus one evidence-only commit. No local PR, merge, close, deployment,
live service/model/config change, host environment replacement, destructive
cleanup, rebase, force-push, or write to owner checkout or main. No inference,
new acquisitions, GPU allocation, model service start/stop, new corpus,
semantic experiment or changed thresholds. No transfer of raw dialogue/media,
credentials, private env files, unrelated host traces or unredacted job paths
to GitHub. A required narrowly scoped private output supplement is different
from public branch evidence; preserve originals locally.

Scope is actual canonical physical delivery and qualified Studio metadata
repair. M13 is explicitly opt-in, both formats, same owner/coarse partition
with witnessed isolated contiguous schedules, ≥1 CPS peak improvement, no
new warning crossing, immutable native and selected-text authority, original
onset and horizon, physical lane and region constraints. Initial allocation
intervals remain initial estimates. No new word/owner/acoustic interpretation.
M4 exact selected text/provenance is protected, not a new semantic system.
M6 reuse is limited to the already witnessed physical schedules rather than
new renderer/acquisition work; no speculative observation cache. No wholesale
experimental branch transplant. M1/M2/M4/M5/M10 model-side lexical authority,
M3/M7 and further compatible M6 consumers stay at the subsequent coherent
decision boundary; do not implement them locally. Preserve existing stacking.
Scoped evidence is not independent natural semantic efficacy or activation.

## T1 — Materialize authenticated source, prepare isolated runtime

Done: exact candidate and accepted baseline checked out clean, matching
commit/tree, instruction blob, authorized remote and repo contracts verified,
canonical interpreters bound; no owner changes. Use supplied exact values
from kickoff (TARGET_SHA, TARGET_TREE, INSTRUCTION_BLOB). No guessed SHAs.
At launch directory /workspace/nvidia-transcribe, native Git and normal
Codex shell route first. If a live command guard requires an RTK prefix for
ordinary complete evidence, use rtk proxy <command...>, record requested and
effective shape; no silent reducer. If actual permission denial, respect it;
use permitted host read-only escalation for necessary observations. No old
V1 OpenCode guards. Serena/GitNexus only for targeted semantic dependency
navigation if actually needed; Probe only supplemental; native source and
actual execution govern. Do not index entire repo or repeat Central design.

Run in Bash, bind actual kickoff variables before executing:
```bash
set -euo pipefail
umask 077
OWNER=/workspace/nvidia-transcribe
BASE=70e8387c740d637087a8520e2104c2af38210986
BRANCH=issue/80
INSTR=.handoff/issue-80/slice-1.md
test "$(pwd -P)" = "$(cd "$OWNER" && pwd -P)"
git -C "$OWNER" remote get-url origin
git -C "$OWNER" fetch origin refs/heads/issue/80
test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$TARGET_SHA"
test "$(git -C "$OWNER" cat-file -t "$TARGET_SHA")" = commit
test "$(git -C "$OWNER" rev-parse "$TARGET_SHA^{tree}")" = "$TARGET_TREE"
test "$(git -C "$OWNER" rev-parse "$TARGET_SHA:$INSTR")" = "$INSTRUCTION_BLOB"
git -C "$OWNER" show "$TARGET_SHA:$INSTR"
git -C "$OWNER" fetch origin refs/heads/main
test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$BASE"
test "$(git -C "$OWNER" rev-parse "$BASE^{tree}")" = 658e2397d9a61be8e60013967402288d30fcbd41
SCRATCH_ROOT=$(mktemp -d "/tmp/nemovox-issue80-s1-${TARGET_SHA:0:12}-XXXXXXXX")
mkdir "$SCRATCH_ROOT/evidence" "$SCRATCH_ROOT/private"
WT="$SCRATCH_ROOT/candidate"
CONTROL="$SCRATCH_ROOT/control"
git -C "$OWNER" worktree add --detach "$WT" "$TARGET_SHA"
git -C "$OWNER" worktree add --detach "$CONTROL" "$BASE"
test "$(git -C "$WT" rev-parse HEAD)" = "$TARGET_SHA"
test "$(git -C "$CONTROL" rev-parse HEAD)" = "$BASE"
git -C "$WT" status --porcelain
git -C "$CONTROL" status --porcelain
git -C "$WT" diff --check "$BASE" "$TARGET_SHA"
git -C "$WT" diff --name-status "$BASE" "$TARGET_SHA"
PY="$OWNER/.venv/bin/python"
STUDIO_PY="$OWNER/.venv-studio/bin/python"
test -x "$PY"
test -x "$STUDIO_PY"
cd "$WT"
export PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1
"$PY" -c 'import sys,nvidia_transcribe; print(sys.executable, nvidia_transcribe.__file__)'
"$STUDIO_PY" -c 'import sys,nvidia_transcribe; print(sys.executable, nvidia_transcribe.__file__)'
ffmpeg -version
node --version
npm --version
```

Inspect origin identity locally, redact any embedded credentials before output;
both worktree statuses must be empty. Keep commands/actual exits and identities.
Do not execute concatenated pasted shell when a current guard requires separate
calls; preserve each exact proof. For an unexpected missing environment, fix
only an unambiguous binding or install required dependencies in an isolated
campaign environment using existing pinned contracts; record actual versions.
No arbitrary .env sourcing. No new host lease or service. Fresh scratch roots
per failed setup/qualification attempt, preserve previous outputs. Do not
precreate producer-owned output leaf. The Central sandbox could compile/test
the optimizer alone, not materialize the repository or execute integrated
tests, so host runtime is the actual integration evidence boundary.

## T2 — Deterministic and consumer qualification

Done: relevant focused checks green, actual staged source imports from WT,
and repository-required Verify coverage satisfied by exact-head Actions or
local equivalent where the connector policy denies trusted dispatch.
Run from WT using both established interpreters where needed:
```bash
cd "$WT"
export PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1
"$PY" -m compileall -q src scripts tests
"$STUDIO_PY" -m pytest -q tests/test_schedule_dwell.py tests/test_studio_api.py
git diff --check "$BASE" HEAD
```
Run every additional repository-native affected regression and non-GPU suite
if exact-head trusted Verify is unavailable, per AGENTS.md/current verify.yml:
```bash
cd "$WT"
export PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1
"$PY" -m pytest -m 'not gpu' -ra
"$STUDIO_PY" -m pytest -m 'not gpu' -ra
cd "$WT/web"
npm ci
npm test
npm run build
```
Use isolated dependencies only; record install/test/build exits, collected
and passed counts, skips/reasons, relevant logs. Do not substitute local
success for an actually failed trusted run. If Central supplies an admitted
same-head PASS for equivalent backend/frontend coverage, do not duplicate it;
focused host tests remain required. Central owns dispatch/readback and PR.
For each command capture complete output privately, real exit before displaying
logs (no tee-status substitution). Example:
```bash
if "$STUDIO_PY" -m pytest -q tests/test_schedule_dwell.py tests/test_studio_api.py > "$SCRATCH_ROOT/private/focused.log" 2>&1; then rc=0; else rc=$?; fi
printf 'FOCUSED_EXIT=%s\n' "$rc"
```
Do not run the same command twice merely because this logging shape is shown.
No changes to expected values, validation guards, fixture semantics, tests,
profiles or tolerances. Routine import/path/config adjustments and mechanical
source corrections limited to explicitly staged design/test invariants; no
new behavior or schema. Preserve failure receipts. Fix unambiguous within-scope
integration problems, rerun affected checks, consolidate diff. Escalate
semantic/API/schema or expected-value changes, authority conflict, new scope,
credential exposure, irreversible action or uncertain remediation. Continue
independent safe work. A source-repair commit must be based on current exact
TARGET_SHA, after confirming branch equals it, and read back remote afterwards;
if head moved, STALE. One source commit only; do not publish transient work.
All final test/producer runs bind the final tested source (fresh scratch output
for invalidated results). Do not relax assertions to manufacture success.

## T3 — Frozen matched actual-render qualification

Done: accepted main and disabled candidate produce identical physical bytes,
lineage, render options and presentation for all admitted cases; enabled
candidate materially improves authored eligible control, protected cases
remain unchanged; all physical outputs reconcile. One representative existing
ordinary completed selected-contract job with SRT and ASS is required for
ordinary-operation evidence, not a requirement for a novel positive. Use
only a known retained output directory under the owner repo outputs or the
known prior #83 accepted retained artifact inventory. Choose before scores,
record selection rule, current input/output SHA256, original metadata and
provenance; prefer a recent ordinary completed job, no score-based selection.
No arbitrary home search or new acquisition. The producer validates the
retained actual bytes/lineage. If unavailable, run synthetic controls without
--retained, classify ordinary qualification BLOCKED, do not simulate a natural
job or relax the criteria. Never rerun prior inference. Use measured auto
placement if retained config used it and dependencies present; fallback
retains ordinary schedule and is explicitly unqualified for measured auto.

```bash
cd "$WT"
export PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1
test ! -e "$SCRATCH_ROOT/private/matched"
# RETAINED is the actual preselected output directory, never a guessed path.
args=(--control "$CONTROL" --candidate "$WT" --expected "$TESTED_SOURCE_SHA" --output "$SCRATCH_ROOT/private/matched")
if test -n "${RETAINED:-}"; then args+=(--retained "$RETAINED"); fi
if "$STUDIO_PY" scripts/qualify_issue80_dwell.py "${args[@]}" > "$SCRATCH_ROOT/private/matched.log" 2>&1; then rc=0; else rc=$?; fi
printf 'MATCHED_EXIT=%s\n' "$rc"
```

TESTED_SOURCE_SHA = actual committed tested source; set equal TARGET_SHA
unless the one source repair commit changed it. This is a CPU-only offline
canonical CLI invocation. Regression suite explicitly forbids model
resolution/lifecycle entry; actual offline subprocesses use the same public
route and preserve original selected-contract and observation bytes.
Record elapsed times, decision counts/reasons, actual output digests, all
applied-owner before/after rates, format and owner preservation; no favorable
resampling. Producer wall bound per arm 180s and fixed five authored controls
plus at most one ordinary retained job (three renders each); solver bounds
12000 ticks/owner, 250000/job, 32 fragments, 256 examined groups. Report
actual costs; no ratio-only claim or inference quality score. For ordinary
case document no opportunities as legitimate, not a failure of conditional
utility. Record no model calls as source-route and host-attested evidence,
not as independently measured inference-service telemetry. Existing
concurrency regressions exercise update, complete, cancel, stage and linked
metadata rejection using deterministic synchronization; keep them intact.

## T4 — Evidence and exact non-force publication

Done: criterion-complete reviewable evidence, explicit missingness, verified
delivery receipt. Public GitHub allowlist: summary.json, checks.json,
friction.yaml, manifest.json under EVIDENCE_ROOT, and optionally original
synthetic physical artifacts if needed (manifest each explicit path; prefer
not to duplicate private supplement). No raw retained dialogue or paths.
Matrix:

|Criterion|Required artifact/observation|Identity/comparison|Privacy|
|---|---|---|---|
|C1 admission|checks.json, source/base/tree/blob readback, status/import receipts|exact tested and baseline|public identities, sanitized paths|
|C2 solver and engineering|checks.json actual focused/Verify exits, counts, skips, regression log excerpts|tested source; CI run/sha if admitted|public sanitized|
|C3 opt-in and consumers|focused CLI/Studio actual render/receipt tests; frontend npm results|same source, option off/on, preserved selected bytes|public sanitized|
|C4 M13 gain and safety|matched plan/results/summary and actual SRT/ASS, metadata/lineage, contract/observation bytes needed to reconcile|main vs candidate off/on, frozen identical input|public synthetic, private retained only when reviewable|
|C5 ordinary workflow|retained ordinary input provenance, source/output hashes, matched outputs and result|one preselected job; no new inference|private minimal supplement, public aggregate|
|C6 Studio repair|deterministic synchronization regressions, link denial, full source diff if repair|tested source, transferred exact delta|public sanitized|
|C7 publication|manifest path/digest/size/criterion/identity, source and evidence heads, complete diff and friction|all required artifacts, no owner/main writes|public safe|

Supporting: runtime versions, work bound counters and elapsed costs; raw host
GPU logs or private environment not required. Archive only missing necessary
private review evidence (normally retained job artifacts with consent and
appropriate sanitization; do not publish private dialogue). If raw private
dialogue cannot be safely transferred, return explicit missingness and
BLOCKED for Central acceptance of the criterion; don't relabel hashes as
content verification. Do not include raw model traces, private backups,
credentials, symlinks or absolute/traversing members. Preserve original
logs privately; export only needed sanitized portions. Manifest every
payload with path, byte size, SHA256, criterion, tested source, comparison
and privacy/provenance. No self-hashing manifest. If a private supplement
is required, use a separate fresh shareable root and explicit regular-file
allowlist; verify archive inventory/hash/readability. Example after constructing
and inspecting the manifest:
```bash
(cd "$SHARE_ROOT" && tar -czf "$SCRATCH_ROOT/issue80-s1-private.tar.gz" --files-from="$PRIVATE_ALLOWLIST")
tar -tzf "$SCRATCH_ROOT/issue80-s1-private.tar.gz"
sha256sum "$SCRATCH_ROOT/issue80-s1-private.tar.gz"
wc -c "$SCRATCH_ROOT/issue80-s1-private.tar.gz"
```
PRIVATE_ALLOWLIST contains only relative normalized regular files including
manifest, outside SHARE_ROOT. Verify equality with manifest and actual payload;
archive not in its own input. If safe public branch evidence sufficient,
do not create private duplicate.

Before source repair push (only if needed) and evidence push, refresh remote:
```bash
git -C "$WT" fetch origin refs/heads/issue/80
test "$(git -C "$WT" rev-parse FETCH_HEAD)" = "$EXPECTED_PARENT"
git -C "$WT" diff --cached --name-status
git -C "$WT" diff --cached --check
git -C "$WT" commit -m "$COMMIT_MESSAGE"
NEW_SHA=$(git -C "$WT" rev-parse HEAD)
test "$(git -C "$WT" rev-parse "$NEW_SHA^")" = "$EXPECTED_PARENT"
git -C "$WT" push origin "$NEW_SHA:refs/heads/issue/80"
git -C "$WT" fetch origin refs/heads/issue/80
test "$(git -C "$WT" rev-parse FETCH_HEAD)" = "$NEW_SHA"
git -C "$WT" rev-parse "$NEW_SHA^{tree}"
git -C "$WT" diff --name-status "$EXPECTED_PARENT" "$NEW_SHA"
```
EXPECTED_PARENT is admitted staged source for repair, final TESTED_SOURCE_SHA
for evidence. Set COMMIT_MESSAGE to a precise refs #80 message. Stage only
explicit reviewed files via git add -- <paths>; no git add -A. Non-force only;
if ambiguous push, inspect remote readback before any retry. For evidence,
ensure exact diff contains only permitted evidence paths, read back each blob
and independently verify hashes/byte counts. Main remote must still equal BASE
or return STALE; preserve completed artifacts. No local PR. Leave owner checkout
unchanged; retain isolated scratch/evidence for Central inspection.

## Terminal handback

Return in conversation and branch evidence, per-criterion PASS/FAIL/BLOCKED,
actual exact source/control/tree/instruction identities, source repairs
with complete diff and reason, original failures and corrected receipts,
final tested source vs evidence-only commit, exact parent/ref readback,
test/CI commands and counts, results/limits, residuals, mutation inventory,
and all evidence fields:
EVIDENCE_PACKET_REQUIRED, GITHUB_EVIDENCE_ROOT, GITHUB_EVIDENCE_COMMIT,
TESTED_SOURCE_SHA, EVIDENCE_REQUIRED_ARTIFACTS, EVIDENCE_INCLUDED_ARTIFACTS,
EVIDENCE_MISSING_ARTIFACTS, EVIDENCE_PRIVACY_CHECK, EVIDENCE_INTEGRITY_CHECK,
EVIDENCE_ARCHIVE_REQUIRED, PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE,
PRIVATE_ARCHIVE_UPLOAD_REQUIRED, CENTRAL_REVIEW_ATTACHMENT_REQUIRED,
EVIDENCE_ARCHIVE_STATUS, EVIDENCE_ARCHIVE_PATH, EVIDENCE_ARCHIVE_SHA256,
EVIDENCE_ARCHIVE_BYTES, EVIDENCE_MANIFEST when applicable. Finish with
REQUIRED_OPERATOR_ACTION=NONE when complete accessible GitHub packet suffices;
otherwise REQUIRED OPERATOR ACTION: Attach <verified private archive path>
to the next Central ChatGPT message if needed. Do not claim acceptance or
promotion. PASS only when all slice criteria supported; FAIL for observed
invariant violation; BLOCKED for missing required evidence/authority; STALE
on source/control movement. No unbounded retries or side campaign.

Canonical GHDEV-10 friction template (return every material event, including
recovered events, actual commands/annotations, not product failures alone):

```text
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
```

Empty form:

```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```

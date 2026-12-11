# Issue #81 slice 3 — consolidate remaining refinement and qualification

## Authority, exact scope and stop boundary

Repo fvanevski/nemovox; branch issue/81; issue #81 under #80. No PR.
Prior executing head 7b65818183ab5a91922b5b457cf62bfd21b6eb6f; screened
evidence head 1a581ea6bd4d44fafce180c64ba492de4a03d63c; Central Studio race
fix 65a73feef3b96f3f7e192124b499a753be63f161. The kickoff supplies exact
new candidate SHA/tree/instruction blob. AGENTS.md and this file govern.
Retain actual Antigravity build-equivalent harness; no harness transition.

LOCAL_AGENT_PRIMARY=build
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
SOURCE_REMOTE_UPDATE=allowed
EVIDENCE_REMOTE_UPDATE=allowed
EVIDENCE_ROOT=.handoff/issue-81/evidence/slice-3
EVIDENCE_PACKET_REQUIRED=yes

The operator handing this contract authorizes its declared tasks, bounded
model expenditure, one new held-out caption-bearing natural original if
available, and allowed branch writes. Do not ask redundant authorization.
Central owns design, implementation, tests, qualification producer, semantic
acceptance and release. Mutable surfaces only Central changed source/test/
producer/docs/instructions in 1a581ea6bd4d44fafce180c64ba492de4a03d63c...candidate.
Mechanical fixes only: actual import/path/env/host-interface issues and
unambiguous syntax/mechanical defects preserving intended behavior and tests.
No substantive semantic fixes, changed expected tests, thresholds, resource
or authority changes, scope expansion, witness-specific treatment or hidden
replay. No new model/assets/download, service eviction, original data mutation,
production deploy/default change/PR/merge/close. No owner-checkout edits.
Stop affected line for unresolved/unknown attempt, unsafe ownership, semantic
regression, incompatible identity, budget exhaustion or stale remote; preserve
original evidence and continue safe independent offline work.

## T1 — exact-head deterministic verification, including Studio race

Run in Bash from /workspace/nvidia-transcribe. Fill literal kickoff identities.
```bash
set -euo pipefail
umask 077
OWNER=/workspace/nvidia-transcribe
cd "$OWNER"
git remote get-url origin
git fetch origin refs/heads/issue/81
HEAD_EXPECTED='<kickoff SHA>'
TREE_EXPECTED='<kickoff tree>'
BLOB_EXPECTED='<kickoff instruction blob>'
test "$(git rev-parse FETCH_HEAD)" = "$HEAD_EXPECTED"
test "$(git rev-parse "$HEAD_EXPECTED^{tree}")" = "$TREE_EXPECTED"
test "$(git rev-parse "$HEAD_EXPECTED:.handoff/issue-81/slice-3.md")" = "$BLOB_EXPECTED"
git ls-remote --exit-code origin refs/heads/issue/81
git show "$HEAD_EXPECTED:AGENTS.md"
git show "$HEAD_EXPECTED:.handoff/issue-81/slice-3.md"
SCRATCH=$(mktemp -d /tmp/nemovox-81-s3.XXXXXXXX)
WT="$SCRATCH/candidate"
git worktree add --detach "$WT" "$HEAD_EXPECTED"
cd "$WT"
test -z "$(git status --porcelain)"
git rev-parse HEAD HEAD^{tree}
PY="$OWNER/.venv/bin/python"
STUDIO_PY="$OWNER/.venv-studio/bin/python"
test -x "$PY"
test -x "$STUDIO_PY"
export PYTHONPATH="$WT/src:$WT"
REGISTRY="${NEMOVOX_MODEL_RESOURCES:-$OWNER/configs/model-resources.local.json}"
REGISTRY=$(realpath "$REGISTRY")
test -f "$REGISTRY"
export NEMOVOX_MODEL_RESOURCES="$REGISTRY"
mkdir "$SCRATCH/evidence"
"$PY" -c 'from pathlib import Path; import nvidia_transcribe as n, scripts.qualify_caption_refinement as q; r=Path.cwd(); assert Path(n.__file__).resolve().is_relative_to(r/"src"); assert Path(q.__file__).resolve().is_relative_to(r/"scripts")'
"$STUDIO_PY" -c 'from pathlib import Path; import nvidia_transcribe as n, scripts.qualify_caption_refinement as q; r=Path.cwd(); assert Path(n.__file__).resolve().is_relative_to(r/"src"); assert Path(q.__file__).resolve().is_relative_to(r/"scripts")'
git diff --check 1a581ea6bd4d44fafce180c64ba492de4a03d63c...HEAD
"$PY" -m compileall -q src scripts tests
"$PY" -m pytest -q tests/test_source_captions.py tests/test_source_recovery.py tests/test_moss_recording.py tests/test_specialist_translation.py tests/test_recording_review.py tests/test_qualify_caption_refinement.py
"$STUDIO_PY" -m pytest -q tests/test_studio_api.py
```
Record actual command exits, logs, import paths and versions. Central trusted
dispatch previously policy-blocked; if no exact-head trusted receipt, use
base-trusted unchanged Verify profile (workflow not modified), local fallback:
```bash
cd "$WT"
"$PY" -m pytest -m 'not gpu' -ra
"$STUDIO_PY" -m pytest -m 'not gpu' -ra
cd "$WT/web"
npm ci
npm test
npm run build
cd "$WT"
git diff --check 1a581ea6bd4d44fafce180c64ba492de4a03d63c...HEAD
```
Use prior compatible Node/npm if Node22 absent; report version, not false CI
equivalence. Keep original logs; no lossy RTK filters. If owner env needed
source authenticated owner .env in child Bash, never print secrets; reassert
PYTHONPATH, registry and scratch paths afterward. Private venv only if needed;
no shared env changes/model install. Routine setup/recovery permitted.
At most one consolidated source repair commit before inference, exact-parent
non-force push and readback, then affected focused and broad checks. No costly
inference if focused/safety/offline tests fail; broad unrelated blocker only
if explicitly scoped, never call it PASS. No semantically altered tests.
Done: exact candidate, Studio regression and full Verify receipts.

## T2 — offline discrimination, zero new model requests

Authenticated prior archive expected paths:
SLICE1=/tmp/nemovox-81.OMaV10Zh/nemovox-issue81-slice1-private.tar.gz
SHA256=483ffa26fcba679d99af1be669dc0c9252162bd664b1bcbd76245768f8eebc7b
manifest=5150d7cbf9f5af17e670663e6638015864791ae94ee97de0671b9e365694efa2
SLICE2=/tmp/nemovox-81-s2.u9qklmBc/nemovox-issue81-slice2-private.tar.gz
SHA256=c067bfede17ab9a3ed0cf469fad709e9edc646801426e5a3cad06939d682bf72
manifest=2053cb35f4ed4f23f50a93f13e90c96e739aa82713f850e924368905e41dc318
522 payloads + manifest, original bytes immutable. If moved locate exact
existing archives using bounded private path search/hash; no regeneration.
```bash
cd "$WT"
SLICE1=/tmp/nemovox-81.OMaV10Zh/nemovox-issue81-slice1-private.tar.gz
SLICE2=/tmp/nemovox-81-s2.u9qklmBc/nemovox-issue81-slice2-private.tar.gz
test "$(sha256sum "$SLICE1" | cut -d' ' -f1)" = 483ffa26fcba679d99af1be669dc0c9252162bd664b1bcbd76245768f8eebc7b
test "$(sha256sum "$SLICE2" | cut -d' ' -f1)" = c067bfede17ab9a3ed0cf469fad709e9edc646801426e5a3cad06939d682bf72
"$STUDIO_PY" -m scripts.qualify_caption_refinement --slice1-archive "$SLICE1" --slice2-archive "$SLICE2" --run-root "$SCRATCH/offline" --offline-only
```
Producer verifies all original payloads and reproduces the actual frozen
native/visual/acoustic evidence, without model inference. It requires
unchanged prior canonical decisions, observed fragment excluded from MT,
distinct valid advisory alternatives retained, max one ordinary crop
displaced and source window/seconds ceilings. Keep exact original and
proposed projections, no conflation of proposed plan with actual observed
frames. Inspect all offline outputs and record typed dispositions. No
new answer key, human annotation, model judgment or witness repair before
live acquisition. If deterministic discrimination fails, stop expensive
work; do not edit expected outcomes. Done: offline-summary PASS and actual
positive, negative, ambiguity and resource-routing evidence.

## T3 — one frozen incremental host campaign

Reuse the three original frozen native inputs and two completed ordinary
controls (exposed/auto and novel_caption/auto). Missing no-caption auto
never dispatched any model call; original cancelled receipt and absence
of meter are checked. This is a bounded completion, not replay of an
unknown request. Prior multimodal arms remain immutable failed/mixed
historical evidence, not passed final-candidate arms. Reuse authenticated
CPU observations and exact supplementary crop raw generation via the
production cache validator, record derived path-relocation provenance.
Do not regenerate existing whole recording ASR or old ordinary controls.
Prior review/MT/early-caption checkpoint not seeded as current selection;
changed treatment may require new effective requests. Do not pretend
seeded elapsed cost is equivalent to historical cold run.

Because the prior novel caption result informed this refinement, do not
call it newly unseen. Freeze at most one genuinely unexposed caption-bearing
natural original, one fresh canonical MOSS input <=1800s; no new negative
original required for the retained negative-availability objective. Select
from existing local media independent of downstream outputs, exclude all
prior slice1 parent hashes, slice2 three originals and explicit exclusions,
and any later exposure or derived lineage; actual supported fr/ja/zh source
language, explicit stream. Use bounded ordinary inspection/provenance, no
new model requests or downloads for selection. If unavailable, record that
fact; do not substitute after outcome. No reference text/expected answer
leakage. Write private "$SCRATCH/holdout.json" exactly:
```json
{"status":"selected","item":{"media":"<actual path>","media_sha256":"<actual sha>","parent_media_sha256":"<same sha>","lineage":"original_recording","language":"<fr/ja/zh>","audio_stream":0,"selection_reason":"<actual caption and prospective selection rationale>","exposure_exclusions":["<actual parent lineage/non-exposure evidence>"]}}
```
or {"status":"unavailable","reason":"<actual evidence>"}. Data placeholders
must be replaced by actual facts. Preserve the selection file pre-execution.
Record actual pre/post GPU and owned systemd/resource identities and relevant
registry (prior registry digest and Qwen execution identity must match).
No unrelated service eviction. Producer freezes exact runtime/registry,
native hashes, settings and arm order. No new fresh native acquisitions for
retained recordings. Six new scored arms maximum, one new full MOSS call
maximum, no reruns.
```bash
cd "$WT"
RUN="$SCRATCH/qualification"
test ! -e "$RUN"
"$STUDIO_PY" -m scripts.qualify_caption_refinement --slice1-archive "$SLICE1" --slice2-archive "$SLICE2" --registry "$REGISTRY" --holdout-plan "$SCRATCH/holdout.json" --run-root "$RUN"
```
Producer repeats cheap archive authentication/offline discrimination before
live work, then fixed order: missing ordinary no-caption Studio arm; new
exposed multimodal CLI; new former-novel-caption multimodal Studio;
new no-caption multimodal Studio; held-out auto then multimodal Studio if
frozen selection admitted. All actual output through canonical CLI/Studio,
seeded verified native cache, no mocked inference. Existing original
ordinary controls not rerun. No auto replay after failure. Stop expensive
work on failed safety gate/unknown/ownership/budget. Preserve valid
partial results. Do not change cohort, thresholds or source after inference.

Predeclared ceilings unchanged from slice2: <=8 early vision requests
(4+4) /300 native wall seconds /120000 uncached+output tokens per arm;
12 recovery windows /180s crop media; <=150 physical Qwen attempts /900s
native wall /2M uncached+output tokens per arm; <=42 supplementary MOSS
invocations /1080s aggregate crop media (includes reused, report physical
computed separately); <=2 specialist batches per arm with existing item
bound; <=300 native rows, <=3600s elapsed admission each arm, <=14400s
campaign admission. One new full recording MOSS max, <=1800s, <=6 new
arms, existing resource timeouts. Dispatch ceilings, never interrupt in-flight
native work just to pass; terminal overshoot explicit failure. Retain actual
raw costs, reuse/relocation and all source/MT/review receipt identities.
No new models or implicit downloads.

Acceptance predeclared:
1. All affected deterministic checks pass, Studio concurrent metadata
   reads safe and link/path rejection unchanged. No arbitrary HTTP retry.
   Offline frozen controls distinguish incomplete literals from real
   competing hypotheses, preserve useful alternatives and canonical truth.
2. Refined actual acquisition increases relevance to gaps/anomalous wording
   without claiming exhaustive recall; ordinary acoustic budget preserved
   except at most one repeated unowned non-overlap nomination with explicit
   displacement. Report every acquired, rejected, deferred candidate and
   observed evidence, compared to old plan and both retained controls.
3. Canonical changes only on existing positive independent acoustic
   admission, unchanged native ledger/owner/timing, no false source
   mutations. Actual advisory MT, review and physical SRT/ASS use bound
   evidence; no inference of omitted polarity or condition from fragments.
   Report gains, harm, mixed, indeterminate and equivalent outcomes.
   A material gain need not be canonical insertion; no unsupported material
   source mutation/new material harm in qualified scope. If source recovery
   does not demonstrate useful correction, distinguish supported advisory
   capability from unsupported occurrence recovery, and recommend explicit
   scoped nonpromotion/deferral rather than inventing success.
4. No-caption discovery stops without positive caption or skips audio-only.
   Record original prior negative result and actual matched new arms. For
   seeded pairs distinguish reuse vs physical work; historical cold vs
   seeded comparisons are descriptive, not cold speed claims. Apply prior
   <=2x baseline +120s bound only to matched comparable cache conditions
   (new held-out cold pair and seeded negative pair separately); report
   all elapsed and early/native/crop/MT costs. Require both arms and owned
   release; no automatic acceptance on partial outcomes.
5. Held-out pair needed for *newly independent* final-candidate caption
   qualification. Prior independent slice2 observations remain valid at
   their original identity; if unavailable or no improvement, retain
   explicit scoped nonpromotion/deferral. No further tuning/reruns under
   this contract. Central assesses blinded source-relative pairs, actual
   acoustic/visual evidence and materially changed allocations; no
   same-model self-grade. A/B text does not independently establish actual
   speech without supporting evidence; retain unknown. Central owns
   semantic and release disposition.
Done: actual all-arm terminal evidence or typed failure, frozen input,
paired assessment/cost, explicit withheld/negative results.

## T4 — complete evidence, one screened publication

Criterion -> evidence -> identity/comparison -> privacy:
B1 exact Verify and Studio race -> all original logs (both interpreters),
focused concurrency/hard-link tests, import identity, exact head/tree/diff,
CI or local base-trusted fallback -> candidate source and existing suite;
screened summary public/raw private.
B2 offline discrimination -> archive/manifest authenticated, actual
slice1/slice2 reprojections, old/new plans/candidates, matched old cases,
advisory/fragment eligibility, no model calls, ordinary displaced reasons
-> immutable prior input, positive/negative controls -> private.
B3 frozen input/continuation -> both archive identities, original status
and cancelled no-caption record/no meter, reused original native hashes,
holdout plan/exclusion/lineage and fresh prep receipt if any -> same
source/runtime/settings, no new full ASR for retained inputs -> private.
B4 actual source evidence -> all new arm canonical source contracts, caption
docs, raw observations, windows/case receipts, rejection/deferred, actual
source decisions, resource/PCM/generation identity and relocated cache
provenance -> current exact source/owner/timing, all cases -> private.
B5 MT/review/physical delivery -> actual request/batch/owner receipts,
translated contracts/checkpoints, supplementary receipts including reuse
eligible IDs, paired-assessment and separate arm key, physical SRT/ASS,
metadata/render inventory -> actual allocations, retained ordinary controls
and changed intervention; original prior arms remain bound by old archive ->
private.
B6 operational -> original CLI/Studio terminal jobs/logs, actual physical
attempt meters and early-cost, CPU/MT/MOSS new vs reused, cost comparison
cache conditions, GPU/lifecycle pre/post restoration, input/output hashes
-> exact runtime/model/registry, actual terminal costs -> private; counts
screened public.
B7 publication -> exact execution SHA/tree/blob; complete source repair diff
if any; per-gate PASS/FAIL/BLOCKED, cost/limits, unknown/deferred, private
archive+manifest hashes, complete canonical friction, evidence commit/tree/
parent/readback -> screened public.

Create private tar.gz from required new/derived evidence, original receipts
needed for current validation, all relevant failed/partial records. Do NOT
duplicate the full extracted prior archives; reference exact original
archive/member hashes, include any actually reused relocated receipt and
new output needed to validate. Exclude raw media/audio/crops/screenshots,
weights/token IDs/secrets/unrelated logs/cache. No symlinks/path traversal.
Manifest every payload relative path/bytes/SHA256, not manifest itself;
verify archive exact member inventory and hashes; report archive path, size,
payload count, archive SHA256, manifest SHA256. Preserve prior archives.
Publish only screened summary.json, checks.json, friction.yaml, manifest.json
under .handoff/issue-81/evidence/slice-3. No private media identity/path,
dialogue, raw native responses, host secrets. Report precise gate status,
aggregate cost/new vs reused, source identity, all blocker classes, archive
digests. At most one non-force evidence-only commit. Before writing,
git ls-remote origin refs/heads/issue/81 exact expected parent; stage only
screened files, inspect staged diff, commit, push HEAD:refs/heads/issue/81,
verify readback ref/tree/delta. If stale do not write; deliver private
archive anyway. Leave main/live Studio untouched, remove isolated worktree
only after evidence preserved (no recursive destructive cleanup). Return
actual harness, role, exact source/tree/blob, all receipts and deviations,
typed gate results and proposed disposition. No PR/merge/deploy/close.

Canonical GHDEV-10 friction block:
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

Empty:
```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```

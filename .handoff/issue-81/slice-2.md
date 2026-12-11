# Issue #81 slice 2 — production integration and qualification

## Authority and scope

Repository fvanevski/nemovox, branch issue/81, issue #81 under #80, no PR.
Read AGENTS.md and this entire file at the kickoff-bound blob. Exact starting
commit/tree/blob supplied in kickoff. Accepted evidence parent
19a0d1b5b9beae2c8a5429eb365906f689a92b0b; slice-1 diagnostic execution
142e0c26a0397157b0964ebd18f361f448c8df87. D1-D4 accepted at diagnostic scope,
D5 blocked for missing preexisting novel native contracts. Reuse prior
observations, not repeat the diagnostic or search same retained corpus.
Prior actual harness Antigravity, retain it. Launch /workspace/nvidia-transcribe.

LOCAL_AGENT_PRIMARY=build (Antigravity build-equivalent)
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
SOURCE_REMOTE_UPDATE=allowed
EVIDENCE_REMOTE_UPDATE=allowed
EVIDENCE_ROOT=.handoff/issue-81/evidence/slice-2
EVIDENCE_PACKET_REQUIRED=yes

Handing this contract to the agent is explicit operator authorization for all
declared actions, including bounded fresh native preparation, matched model
calls, routine preparation and repair, and authorized branch publication.
No redundant approval. No deployment, default promotion, merge, issue
closure, PR creation, unrelated service eviction, new models, implicit
downloads, parallel production paths, unrelated cleanup, history rewriting,
or original media mutation.

Central authored production code, tests, docs and qualification producer.
Mutable source surfaces: ONLY files changed by Central between accepted
parent and kickoff commit. Allow routine shell/env/path/dependency/config
repair, mechanical/static fixes and unambiguous host-interface adaptation
preserving intended behavior and tests. No semantic redesign, changed API
or schema, new expected test values, weakened tests/evidence/security, altered
thresholds, witness-specific policy or broadened acquisition. Record every
deviation and diff. Escalate semantic/design/source-authority conflicts,
unexpected head movement, unsafe or out-of-scope mutation, secrets, unknown
native attempt, unverified owned release, material semantic regression or
budget exhaustion. Stop affected line, continue independent safe work. No
automatic replay of failed/unknown acquisitions or favorable resampling.

## T1 — exact candidate and deterministic Verify

Run Bash in owner checkout, with literal values from kickoff:
```bash
set -euo pipefail
umask 077
OWNER=/workspace/nvidia-transcribe
cd "$OWNER"
git remote get-url origin
git fetch origin refs/heads/issue/81
HEAD_EXPECTED='<kickoff SHA>'
TREE_EXPECTED='<kickoff tree>'
BLOB_EXPECTED='<kickoff blob>'
test "$(git rev-parse FETCH_HEAD)" = "$HEAD_EXPECTED"
test "$(git rev-parse "$HEAD_EXPECTED^{tree}")" = "$TREE_EXPECTED"
test "$(git rev-parse "$HEAD_EXPECTED:.handoff/issue-81/slice-2.md")" = "$BLOB_EXPECTED"
git show "$HEAD_EXPECTED:.handoff/issue-81/slice-2.md"
git ls-remote --exit-code origin refs/heads/issue/81
SCRATCH=$(mktemp -d /tmp/nemovox-81-s2.XXXXXXXX)
WT="$SCRATCH/candidate"
git worktree add --detach "$WT" "$HEAD_EXPECTED"
cd "$WT"
test -z "$(git status --porcelain)"
git rev-parse HEAD HEAD^{tree}
PY="$OWNER/.venv/bin/python"
test -x "$PY" || PY="$OWNER/.venv-studio/bin/python"
test -x "$PY"
export PYTHONPATH="$WT/src:$WT"
"$PY" -c 'from pathlib import Path; import nvidia_transcribe as n, scripts.qualify_caption_source as q; r=Path.cwd(); assert Path(n.__file__).resolve().is_relative_to(r/"src"); assert Path(q.__file__).resolve().is_relative_to(r/"scripts")'
REGISTRY="${NEMOVOX_MODEL_RESOURCES:-$OWNER/configs/model-resources.local.json}"
test -f "$REGISTRY"
REGISTRY=$(realpath "$REGISTRY")
export NEMOVOX_MODEL_RESOURCES="$REGISTRY"
mkdir -p "$SCRATCH/evidence"
git diff --check 19a0d1b5b9beae2c8a5429eb365906f689a92b0b...HEAD
"$PY" -m compileall -q src scripts tests
"$PY" -m pytest -q tests/test_source_captions.py tests/test_source_recovery.py tests/test_specialist_translation.py
```
Keep actual command exits and logs separately. Verify interpreter and
candidate import paths. If actual known owner .env is necessary, source in
child Bash with set -a / source / set +a, then reassert PYTHONPATH, registry,
worktree and scratch paths. Never print secrets. For missing CPU/Studio
dependencies use private scratch venv with declared project dependencies
(normal CPU dependency install allowed), not shared env mutation. No model
downloads. Native git, Python, ffprobe, GPU and systemd ownership observations
primary. Semantic navigation only for specific questions; no lossy RTK filtering
of actual receipts/errors/hashes.

Trusted exact-head Actions Verify preferred if Central already produced a
valid receipt. Otherwise run repo-native local fallback:
```bash
cd "$WT"
PYTHONPATH="$WT/src:$WT" "$PY" -m pytest -m 'not gpu' -ra
cd "$WT/web"
npm ci
npm test
npm run build
cd "$WT"
git diff --check 19a0d1b5b9beae2c8a5429eb365906f689a92b0b...HEAD
```
Record Node/npm versions, prefer Node 22 per Verify. Recover ordinary npm
errors without lockfile changes or weakened checks. At most one consolidated
non-force mechanical repair commit before inference; prove exact remote
parent, complete source diff, tree and readback. Rerun affected checks.
No model calls against a failed safety/focused gate. If broader Verify
unavailable, label BLOCKED; proceed host evidence only if safety and focused
checks green and blocker demonstrably unrelated. Do not alter expected
outcomes. Done T1: exact executing identity, all actual receipts, no
unexplained diff.

## T2 — freeze cohort and actual resource identities BEFORE inference

Prior archive expected at /tmp/nemovox-81.OMaV10Zh/nemovox-issue81-slice1-private.tar.gz.
Archive SHA256 483ffa26fcba679d99af1be669dc0c9252162bd664b1bcbd76245768f8eebc7b,
manifest SHA256 5150d7cbf9f5af17e670663e6638015864791ae94ee97de0671b9e365694efa2.
If moved find exact existing archive by hash, not regenerate. Read private
inventory/manifest and original native path from archive. Verify exposed
original hashes. Reuse previous complete exposure inventory; extend with
any subsequent exposure/parent identities. No repeat retained-corpus search.
Select at most two existing independently unexposed natural original
recordings, never derived crops or new encodes of previously exposed parent:
one caption-bearing, one suitable no-caption control (prefer video without
source-language dialogue captions; audio-only natural original is a valid
negative availability control, not evidence of video-wide absence). Use known
media provenance and bounded inspection independent of downstream results.
No downloads. Each <=1800s, actual supported language and audio stream.
Freeze selections before any MOSS/model result. Do not replace after outcomes.
If a role unavailable omit it, explain evidence and blocker. No expected
answer/reference wording to models.

Write "$SCRATCH/cohort.json":
```json
{
  "schema":"nemovox-81-qualification-inputs/v1",
  "selection_basis":"Actual prospective selection and non-exposure rationale",
  "exclusions":["Actual prior identity and parent lineage exclusions"],
  "items":[
    {"role":"exposed","media":"<original path from prior archive>","media_sha256":"<actual SHA>","parent_media_sha256":"<same SHA>","lineage":"original_recording","language":"zh","audio_stream":0,"contract":"<prior native path>","selection_reason":"Accepted diagnostic control"},
    {"role":"novel_caption","media":"<actual original path>","media_sha256":"<actual SHA>","parent_media_sha256":"<same SHA>","lineage":"original_recording","language":"<actual supported language>","audio_stream":0,"selection_reason":"<actual non-exposure and caption basis>"},
    {"role":"novel_no_caption","media":"<actual original path>","media_sha256":"<actual SHA>","parent_media_sha256":"<same SHA>","lineage":"original_recording","language":"<actual supported language>","audio_stream":0,"selection_reason":"<actual non-exposure and negative-control basis>"}
  ]
}
```
Use verified actual stream/language, not placeholder values. These are data
fields, not invented facts. Record registry SHA, actual role bindings,
runtime/GPU ownership pre/post (nvidia-smi and applicable read-only systemd
ownership checks under AGENTS). No external unit eviction or alternate
endpoint. Producer freezes plan, hashes, Qwen execution identity, role
bindings, settings, order and cost ceilings. Done T2: pre-outcome cohort
and exposure evidence, exact resources, no answer leakage.

## T3 — bounded matched production qualification

```bash
cd "$WT"
PRIOR=/tmp/nemovox-81.OMaV10Zh/nemovox-issue81-slice1-private.tar.gz
test "$(sha256sum "$PRIOR" | cut -d' ' -f1)" = 483ffa26fcba679d99af1be669dc0c9252162bd664b1bcbd76245768f8eebc7b
RUN="$SCRATCH/qualification"
test ! -e "$RUN"
PYTHONPATH="$WT/src:$WT" NEMOVOX_MODEL_RESOURCES="$REGISTRY" "$PY" -m scripts.qualify_caption_source --plan "$SCRATCH/cohort.json" --prior-archive "$PRIOR" --registry "$REGISTRY" --run-root "$RUN"
```
If archive relocated set PRIOR to verified exact file. Producer reprojects
all six prior exposed observations through production policy without additional
diagnostic calls, then one matched production pair per admitted original
(up to six arms). Exposed pair uses accepted immutable native contract and
real CLI. Novel cases use exactly one fresh canonical MOSS call per original
and same frozen native inputs for both arms through actual isolated Studio
HTTP route, queue and CLI worker; seed exact native checkpoint before queue
dispatch, no mock responses. Ordinary auto vs explicit multimodal, same
resources/language/English controls, no glossary/answer leakage. The physical
attempt meter is beneath native retry logic. Existing journal and lifecycle
guards remain authoritative.

Prospective ceilings: <=2 fresh whole-recording MOSS calls, 1800s media each,
300 native occurrences per original, <=6 arms. Per arm: 12 recovery crops/
180s source recovery (existing); <=8 early vision windows (4 discovery + 4
targeted), 300s native wall and 120000 work tokens early vision; 150 physical
native Qwen attempts, 900s native wall, 2M uncached prompt+output tokens;
42 supplementary MOSS calls/1080s crop media aggregate including review;
<=2 specialist batches (primary + conditional fallback), bounded item count;
3600s elapsed admission, 14400s whole campaign admission. Bounds are dispatch
gates, not authorization to interrupt in-flight native work. Record overshoot,
preserve terminal receipt, stop further dispatch. Existing CPU resource/
worker/timeout contracts remain. No unverified attempt replay, new models,
artificial model outputs, altered expected values, post-outcome threshold
relaxation or re-run of a failed campaign. If producer errors, retain original
status and partial data; continue independent offline checks, do not restart.
Mechanical runner error before any inference may be fixed under T1 only.
No source modifications or rescoring after expensive work without Central.

Predeclared acceptance:
- All affected deterministic checks and lineage validators pass. Native
  observation ledger unchanged. No consequential unsupported new source
  mutation, polarity, timing/owner, lexical admission or new material harm.
  Unknown evidence stays unknown. Abstention is not automatic success.
- Account separately for discovery, acquisition relevance, native clause/
  repetition/adjacency/conflict, acoustic corroboration, admission, actual
  translation/review and delivery; compare supported material recovery/
  correction and false insertions/rewrites, unresolved alternatives, reviewer
  use, negative-control cost; all differences, not selected positives.
- Both independently novel roles needed for full scoped host acceptance.
  Exposed development controls are not independent generalization. If material
  utility not demonstrated, report scoped nonpromotion/deferral, not PASS.
  Central independent source-relative assessment from paired A/B projection
  and original evidence; arm key separate. No same-model self-grade or claim
  of exhaustive recall.
- Compare actual total elapsed, model attempts, acquisition/recovery/MT/
  review cost, work tokens and lifecycle. Prospective operational review
  bound candidate elapsed <=2x control +120s; early vision within own bounds.
  Negative no-caption should end after discovery or skip; audio-only zero
  early vision. Above-bound -> cost-blocked or scoped nonpromotion, not
  threshold relaxation. No requirement every specimen improve.
- Verify actual SRT/ASS physical owner/timing lineage, native source, MT
  receipts and all costs; no unknown lifecycle. Deterministic ordinary/
  disabled/bypass/failed/unknown/continuation coverage. Report
  COMPLETE_PENDING_CENTRAL_ADJUDICATION rather than self-accept.
Done T3: matched actual host/delivery/cost evidence, blinded comparison,
or typed blocker retaining partial original data.

## T4 — evidence and one publication

Required matrix (criterion -> artifact -> command/observation and identity ->
privacy):
A1 deterministic -> actual focused/CPU/Studio/frontend logs/counts, import
identity, diff, executing head/tree, CI or fallback receipt -> exact candidate
and baseline behavior -> screened public summary; raw private.
A2 exposed -> authenticated prior archive+manifest and exposed-reprojection.json
-> unchanged native + six acquired visual observations; compare classifications
without reacquisition -> private.
A3 novelty -> cohort/frozen plan, exclusions, media/native hashes, prep meters
and terminal receipts -> one original per novel role, one MOSS per original,
shared native per pair, pre-outcome selection -> private.
A4 source -> canonical-source/translated contract, source-quality, early
caption checkpoint, acoustic case observations/receipts, windows, rejected/
deferred/unknown, all source decisions and native ledger -> exact owner/source/
timing and independent acoustic evidence, both arms -> private.
A5 MT/review/delivery -> actual specialist batch/owner receipts, translated
contract, review evidence/checkpoints, paired-assessment.json and separate
arm-key.json, physical SRT/ASS and metadata/delivery inventory -> actual
source-to-MT/review bindings, semantic comparison and delivery -> private.
A6 operational/cost -> actual CLI and Studio terminal/job/child logs,
per-arm meter, cost-comparison, stage cost, runtime and GPU/unit pre/post
-> same registry/actual Qwen identity, physical attempts/terminal and owned
release/restoration -> private, counts screened public.
A7 provenance -> per-criterion PASS/FAIL/BLOCKED, all deviations, final
execution head/tree/blob, publication exact parent/commit/tree/readback,
archive + manifest hashes, friction -> public screened.
Supporting: bounded source-relative notes, no expected answer leakage or
same-model acceptance grading.

Assemble private bounded archive with original required evidence, including
actual response/receipt JSON, all selected relevant cases, contracts, SRT/ASS,
assessment and cost. No raw media/audio/crops/screenshots/weights/token IDs/
credentials/unrelated logs or unnecessary caches. Preserve failed/partial
results. If necessary evidence too large report exact omission/hash and retain
original locally, not silent drop. Manifest relative path, bytes, SHA256 for
every payload regular file, excluding manifest itself, exact inventory, no
symlinks/path traversal. Return tar.gz path, size, archive SHA256, manifest
SHA256 and counts; operator attaches privately in chat.
Publish ONLY screened summary.json, checks.json, friction.yaml, manifest.json
under .handoff/issue-81/evidence/slice-2. No private media IDs/paths/dialogue/
raw model output. Include full execution identity, archive hashes, cost
counts, blockers. At most one evidence-only commit, following any one
consolidated mechanical repair commit. Check git ls-remote origin
refs/heads/issue/81 equals exact expected parent; stage only screened files,
inspect staged diff, commit, push HEAD:refs/heads/issue/81 non-force, read
back remote ref and tree. No PR creation, merge, deploy or closure. If stale,
do not write; deliver private evidence. Distinguish execution from evidence
commit, leave owner checkout/live Studio untouched; remove isolated worktree
only after evidence preserved, retain private archive.

Handback: actual harness/role, exact source SHA/tree/instruction blob, every
criterion disposition, command/CI receipts, input/arm/resource identities,
cost, repairs and full diff, all failures/deferred/unknown, semantic and
delivery evidence, archive/manifest, publication parent/head/tree/readback,
cleanup, residuals. Central owns acceptance, PR/review and release.
Return the following canonical GHDEV-10 block, including empty form:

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

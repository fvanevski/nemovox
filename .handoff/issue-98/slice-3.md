# Issue 98 slice 3 — bounded novel-input admission and continuation

Read AGENTS.md, docs/issue-98-b3-continuation.md, original
docs/issue-98-b3-qualification.md and scripts/qualify_issue98.py.
Central owns candidate and qualification code. Build-equivalent intent;
Antigravity, Codex CLI, Claude Code interchangeable. Record actual harness.
No edits to source/tests/thresholds, no semantic remediation. Mechanical
command/path/config binding corrections in private scratch allowed. Stop on
source defect, unsafe mutation, material semantic decision, missing admission,
or runtime failure. No rerun after native attempt; no repeated Case 1 or
original Case 2 execution. No PR, merge, deploy, closure, original media/data
mutation, unowned service mutation or external acquisition/model download.

## T1 identity and changed-boundary Verify

Use operator-supplied exact STAGED_SHA/STAGED_TREE/INSTRUCTION_BLOB.
Launch root /workspace/nvidia-transcribe, owner checkout untouched.
  git remote get-url origin
  git fetch origin refs/heads/issue/98
  git rev-parse FETCH_HEAD
  git rev-parse FETCH_HEAD^{tree}
  git rev-parse FETCH_HEAD:.handoff/issue-98/slice-3.md
Check exact identities; confirm remote main still accepted.
  umask 077
  SCRATCH=$(mktemp -d /workspace/nemovox-98-b3-cont.XXXXXXXX)
  git worktree add --detach "$SCRATCH/candidate" "$STAGED_SHA"
  cd "$SCRATCH/candidate"
  PY=/workspace/nvidia-transcribe/.venv/bin/python
  export PYTHONPATH=src:.
  "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.qualify_issue98 as q; r=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(r/"src"); assert Path(q.__file__).resolve().is_relative_to(r/"scripts")'
  git diff --exit-code HEAD --
  git diff --check cca437702c9279a4a01b1f6db6db2d111093b9c2..HEAD
  "$PY" -m compileall -q scripts/qualify_issue98.py tests/test_issue98_continuation.py
  "$PY" -m pytest -q tests/test_issue98_continuation.py
Authenticate prior B3 and B12 archive SHA and manifests. Execute offline
prior admission from the new code, not old runner:
  "$PY" -c 'import sys; from scripts.qualify_issue98 import prior_evidence; p=prior_evidence(sys.argv[1]); print(p["accepted_exposed_pair"], p["attempts_reserved"], p["unknown_work_attempts"], p["unknown_reservation_charge"])' "$PRIOR_B3_ARCHIVE"
No replay. Verify actual delta from prior evidence commit only driver,
new tests and continuation docs/instructions. Prior local 207 focused,
1234 non-GPU, 16 frontend and build receipts retain producing identity;
production paths unchanged. No repeated entire suite solely for bookkeeping.
If new focused verification fails, preserve evidence; no qualification or
semantic source repair. Trusted exact-head Actions remains promotion gate;
record actual run availability. Connected dispatch previously blocked; no
bypass and no duplicate dispatch. Confirm real registry path and SHA, exact
runtime continuity before spending on prep (use observed prior registry and
runtime commitments, read-only observe_runtime if needed). No installation
changes. Capture nvidia-smi/resource states before and after owned work.

## T2 freeze novel specimens

Follow protocol. Start with new completed ordinary retained jobs, use
actual canonical artifact identities and source-first independent screening.
Otherwise at most two novel natural local clips from lawful existing media,
one likely caption-empty and one positive dialogue-caption/control.
Do not inspect selected English for screening. Record original family/
exposure membership and rejection reasons; no new input if unsuitable.
Freeze original source media identity, selected audio stream and interval
before ASR. Use the same canonical selected models, verify local assets and
owned lifecycle before any inference. No new source correction or audio
assessment. If local viewer/independent source-relative screening unavailable,
return concrete missing criterion; no remote media upload. Source-first
model-mediated assessment may use bounded canonical text/context, no same
Qwen4 self-grading or independent hearing claim.

For each admitted new clip, bind MEDIA (existing read-only original),
START (seconds), DURATION (45–120 seconds), AUDIO_INDEX (actual zero-based
audio ordinal), LANG (actual source language), CLIP (fresh private .mkv),
PREP (fresh private output directory). Use ffprobe to verify actual usable
video/audio and interval before clipping; preserve original hash and actual
mapping. No subtitles added/removed in visible pixels, no transformations
beyond local trim/reencode preserving content. Command shapes:
  ffprobe -v error -show_streams -show_format -of json "$MEDIA"
  ffmpeg -nostdin -n -v error -ss "$START" -i "$MEDIA" -t "$DURATION" -map 0:V:0 -map "0:a:$AUDIO_INDEX" -c:v libx264 -preset fast -crf 18 -c:a aac -b:a 192k "$CLIP"
  ffprobe -v error -show_streams -show_format -of json "$CLIP"
Verify duration, selected stream, hash, actual audio/video mapping, offset
and content; if unsuitable stop, not replace after execution. Preparation:
  "$PY" -m nvidia_transcribe.cli generate-subtitles "$CLIP" --output-dir "$PREP" --source-language "$LANG" --target-language en --audio-stream 0 --model-resources "$REGISTRY" --translator specialist --source-quality off --translation-review off --review-evidence off --ass-layout auto --formats srt,ass --episode-stem qualification
One ASR/MT preparation per frozen excerpt; no replay after failed native
worker attempt. Preserve actual exit/terminal and native source/MT receipts,
resource release, translated.contract.json, translation.checkpoint.json,
subtitles.metadata.json, presentation.observations.json and their hashes.
No sidecar/user directory writes. Verify exact presentation binding,
canonical MT/checkpoint, actual media content and no review. If output
missing/invalid, record blocker, do not fabricate.
For existing admitted jobs no prep. Source-relative screening of generated
source/context before candidate inference, select first eligible complete
allocation in frozen clip. Complete keys and private spec as original schema
plus novel strata/exposure constraints in continuation. Freeze actual
inventory/spec/key digests. If no eligible cases, skip T3 native entirely.

## T3 remaining qualification (new cases only)

From exact candidate root:
  SPEC="$SCRATCH/spec.json"
  SPEC_SHA=$(sha256sum "$SPEC" | cut -d' ' -f1)
  "$PY" -m scripts.qualify_issue98 prepare --root "$PWD" --commit "$STAGED_SHA" --registry "$REGISTRY" --spec "$SPEC" --spec-sha256 "$SPEC_SHA" --b12 "$B12_ARCHIVE" --prior-b3 "$PRIOR_B3_ARCHIVE" --output "$SCRATCH/plan"
  PLAN="$SCRATCH/plan/plan.json"
  PLAN_SHA=$(sha256sum "$PLAN" | cut -d' ' -f1)
  "$PY" -m scripts.qualify_issue98 run --root "$PWD" --commit "$STAGED_SHA" --registry "$REGISTRY" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --prior-b3 "$PRIOR_B3_ARCHIVE" --output "$SCRATCH/campaign" --confirm-live
No old plan, exposed A/B/C, or original Case 2. Same registry/runtime
for pooling. Preserve every arm, every failed request and original
partial summaries. Do not change schema or native recovery settings.
No retries after native attempt. Only known pre-dispatch mechanical
path/CLI error may be corrected with unchanged frozen inputs and full
friction record. If native error, retain exact verified failure/unknown
work and lifecycle; do not mask original error with cleanup claim. If
source defect, return exact failure. If original C logs accessible, bounded
read-only digest-bound diagnostic projection; no separate campaign.

## T4 evidence and acceptance boundaries

Private evidence matrix:
- Prior pair: archive and plan/producing SHA, hash-verified carried-forward
  A/B work and equal output, no new acquisition or regeneration.
- Driver: exact new source/tree, import/static/focused test receipts,
  prior-evidence authentication, verified-error versus unverified accounting,
  durable partial-summary regression and actual execution.
- Novel preparation: original media/stream/family/interval commitments,
  actual local clip SHA and offset, pre-outcome screening/keys, source/MT/
  presentation contract/checkpoint/metadata, original CLI receipts,
  resource admission/release and no-source-rewrite proof.
- Matched utility: actual new A/B request/receipt identity, complete ownership,
  actual selection/replay and delivery, known/unknown native work, positive
  evidence/citation protection; count shared acquisition once per logical arm
  and once total physically. Preserve prior failed C. D actual integrated
  nominations/delivery; C new proposal only if isolable.
- Grade independently blinded complete allocations from actual source/context
  and admissible observations, A initial/A supplemental/C and A/B/D
  selected; stable labels by SHA256(plan hash + case + arm), sealed mapping,
  no arm/reasons/cost in assessor view. If independent assessor unavailable,
  Central receives blind packet and grade pending. No independent acoustic
  claim. Apply original frozen thresholds; no promotion or auto acceptance.
- Lifecycle/preservation: actual before/after input hashes, owner repo HEAD/
  tracked diff, registry, resource states, every success/failure release.
  Separate stage_completed from gpu_restored. Record exact remaining blockers.

Private owner-only tar.gz, all normalized regular files mode 0600,
manifest.json {items:{name:{size,sha256}}}, include new originals/projections,
no old archive duplication, no raw media/weights/secrets/visual image
base64. Full exact visual wires retained privately on host only, archive
wire digest/redacted structural projection/frame hashes. Return original
archive path, size, SHA256, manifest SHA256 and counts. Keep private source/
English, IDs, keys, paths, raw logs out of Git.

Public sanitized evidence only .handoff/issue-98/evidence/slice-3/:
README.md, admission.json, cohort.json, qualification-summary.json,
verification.json, preservation.json, commands.json, friction.yaml,
manifest.json. Bind eight payloads by SHA256/size. Report producing
candidate full SHA/tree/instruction blob, prior archive commitment,
actual aggregate new/carry-forward costs including errors and unknown,
missing strata, tests, no inferred grades, private archive commitment.
Before publishing, exact remote issue/98 head must still equal STAGED_SHA.
Stage only these nine files in isolated worktree, git diff --cached --check,
commit "Record issue 98 B3 continuation evidence", non-force push
HEAD:refs/heads/issue/98, read back exact commit/parent/tree/path inventory.
If ref changed, STALE, retain private evidence, no overwrite. No PR/merge/
deploy/close. Return conversation handback and original private archive,
including partial or blocked state, every material limitation and friction.

COMMAND_SHAPE_FRICTION:
  encountered: "<yes|no>"
  events:
    - scenario: "<...>"
      requested_shape: "<...>"
      effective_shape: "<...|same-as-requested|unknown>"
      rewrite_provenance: "<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>"
      event_kind: "<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>"
      execution_effect: "<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>"
      correction_or_annotation: "<...>"
      replacement_shape: "<...|none>"
      recipe_reference: "<...|none>"
      resource_reference: "<...|none>"
      contract_conflict: "<yes|no|uncertain>"
      durable_gap_candidate: "<yes|no|uncertain>"
  omitted_sensitive_values: "<yes|no>"
COMMANDS_MATCH_HANDOFF: "<yes|no>"

Empty form:
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"

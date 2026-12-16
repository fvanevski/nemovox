# Issue 98 slice 4 — focused contextual refinement qualification

Read AGENTS.md, docs/issue-98-identity-refinement.md,
scripts/qualify_issue98_identity.py and the original slice-3 preparation
contract. Build-equivalent permissions; Antigravity, Codex CLI and Claude
Code interchangeable. Central authored implementation, protocol and tests.
No semantic/source/test/threshold remediation, no new model, external
service, historical unmodified replay, PR, merge, deployment or closure.
Allow ordinary private host/path mechanics; preserve actual failed evidence.

## T1 exact candidate and changed verification

Launch /workspace/nvidia-transcribe. Owner checkout untouched.
  git remote get-url origin
  git fetch origin refs/heads/issue/98
  git rev-parse FETCH_HEAD
  git rev-parse FETCH_HEAD^{tree}
  git rev-parse FETCH_HEAD:.handoff/issue-98/slice-4.md
Compare exact kickoff identities. Verify origin main unchanged.
  umask 077
  SCRATCH=$(mktemp -d /workspace/nemovox-98-identity.XXXXXXXX)
  git worktree add --detach "$SCRATCH/candidate" "$STAGED_SHA"
  cd "$SCRATCH/candidate"
  PY=/workspace/nvidia-transcribe/.venv/bin/python
  export PYTHONPATH=src:.
  "$PY" -c 'from pathlib import Path; import nvidia_transcribe, scripts.qualify_issue98_identity as q; r=Path.cwd(); assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(r/"src"); assert Path(q.__file__).resolve().is_relative_to(r/"scripts")'
  git diff --exit-code HEAD --
  git diff --check d0d74c1114a2adb8e2ab54a74152b2a3ee5ca19f..HEAD
  "$PY" -m compileall -q src scripts tests
  "$PY" -m pytest -q tests/test_evidence_proportionality.py tests/test_recording_review.py tests/test_issue98_continuation.py tests/test_issue98_identity_refinement.py
  "$PY" -m pytest -m "not gpu" -ra
Production review changed: full non-GPU and Studio required, not prior
head's green result. Frontend source unchanged, prior frontend evidence
retains its original producing identity; trusted exact-head Verify remains
promotion gate. If trusted exact-head run exists use actual relevant
receipt rather than duplicate equivalent local full suite. No live work on
failed deterministic gate. Read-only prior archive admission:
  "$PY" -c 'import sys; from scripts.qualify_issue98_identity import retained; p,d,w=retained(sys.argv[1],sys.argv[2]); print({k:p[k] for k in ("attempts_reserved","visual_reserved","known_work_tokens","unknown_reservation_charge","runtime_identity")}); assert len(d)==2' "$CONTINUATION_ARCHIVE" "$PRIOR_B3_ARCHIVE"
Authenticate all retained inputs, registry and runtime before new work.
Exact runtime preflight shape (private output outside source):
  "$PY" -c 'import sys; from pathlib import Path; from nvidia_transcribe.model_resources import load_model_resources; from scripts.qualify_practical_review import observe_runtime; r=load_model_resources(sys.argv[1]).resolve("translation_review",require_local_paths=True); print(observe_runtime(r,Path(sys.argv[2]))["identity"])' "$REGISTRY" "$SCRATCH/runtime-preflight.json"
No repeat preflight solely for bookkeeping. No credential output.
Check GPU capacity and owned resource availability before each prep.

## T2 new natural inputs, then freeze

Use protocol exact bounds and chronological/independent screening. Prior
retained Japanese and Mandarin diagnostics already bound in prior archive
plan; no new frame acquisition. Use actual original paths/hash and actual
retained keys, not extracted substitute media. New cases optional 0–2; use
new ordinary jobs if available, otherwise at most two natural short clips
from distinct novel families under 45–120 s each, <=240 s total, prior
slice-3 30-minute prep admission. No new prep for old families.
Freeze actual original interval/family/stream and source-first criteria.
For local caption band screening use grayscale, not RGB: extract bounded
frames using ffmpeg -nostdin -v error -ss "$START" -i "$MEDIA" -t "$DURATION" -map 0:V:0 -vf "fps=1/4,scale=640:360,format=gray" -f rawvideo -pix_fmt gray "$SCRATCH/screen.gray" (fresh path; do not overwrite).
  "$PY" -c 'import sys; from pathlib import Path; from nvidia_transcribe.presentation import observe_frame; b=Path(sys.argv[1]).read_bytes(); n=640*360; assert len(b)%n==0; print([observe_frame(b[i:i+n],640,360) for i in range(0,len(b),n)])' "$SCRATCH/screen.gray"
This is only geometric/brightness screening, not caption truth.
For each separately frozen new clip bind MEDIA/START/DURATION/AUDIO_INDEX/
LANG/CLIP/PREP; exact command from prior successful preparation:
  ffprobe -v error -show_streams -show_format -of json "$MEDIA"
  ffmpeg -nostdin -n -v error -ss "$START" -i "$MEDIA" -t "$DURATION" -map 0:V:0 -map "0:a:$AUDIO_INDEX" -c:v libx264 -preset fast -crf 18 -c:a aac -b:a 192k "$CLIP"
  ffprobe -v error -show_streams -show_format -of json "$CLIP"
  "$PY" -m nvidia_transcribe.cli generate-subtitles "$CLIP" --output-dir "$PREP" --source-language "$LANG" --target-language en --audio-stream 0 --model-resources "$REGISTRY" --translator specialist --source-quality off --translation-review off --review-evidence off --ass-layout auto --formats srt,ass --episode-stem qualification
One actual preparation per frozen clip, no retry after native worker
attempt, no source/MT fabrication, no model download. Capture original
source/stream/crop offset, input hashes, actual native source/MT receipts,
presentation/metadata/checkpoint, resource admission/release.
After actual source-first screening freeze source keys independent of
Qwen4 candidate, inventory/exclusions, spec schema as slice 3. No prior
English or candidate output during selection. Two genuinely novel families
or missing stratum; no additional source clip after candidate result.
If no eligible novel case, spec cases=[]; diagnostic can proceed, v2
promotion blocked. Preserve actual source-first uncertainty.

## T3 one finite campaign

From candidate root with verified source/runtime and frozen private spec:
  SPEC="$SCRATCH/spec.json"
  SPEC_SHA=$(sha256sum "$SPEC" | cut -d' ' -f1)
  "$PY" -m scripts.qualify_issue98_identity prepare --root "$PWD" --commit "$STAGED_SHA" --registry "$REGISTRY" --spec "$SPEC" --spec-sha256 "$SPEC_SHA" --prior-b3 "$PRIOR_B3_ARCHIVE" --continuation "$CONTINUATION_ARCHIVE" --output "$SCRATCH/plan"
  PLAN="$SCRATCH/plan/plan.json"
  PLAN_SHA=$(sha256sum "$PLAN" | cut -d' ' -f1)
  "$PY" -m scripts.qualify_issue98_identity run --root "$PWD" --commit "$STAGED_SHA" --registry "$REGISTRY" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --prior-b3 "$PRIOR_B3_ARCHIVE" --continuation "$CONTINUATION_ARCHIVE" --output "$SCRATCH/campaign" --confirm-live
No old CLI runner, no re-execution of old exposed adequate pair/original
Case 2 or old C. No recovery of new unknown or failed native attempt.
Matched A/B new cases and one integrated D only as driver; no extra
C, no forcing gate, no new audio. Exact retained compatible observation
only; mismatch must not trigger acquisition. Stop on native failure,
source defect, unsafe authority, or budget limit; preserve partial.
Before first inference a known mechanical error may be corrected with
unchanged inputs and recorded friction; no source/test fix.

## T4 evidence and return

Map criterion -> actual original evidence -> identity -> PASS/FAIL/BLOCKED.
For retained diagnostics actual proposal/selection/nomination and original
compatible observations or explicit blocked mismatch; no new visual. For
authored control actual complete proposal, three distinct people/title
attachment, no natural or actual delivery claim. For novel cases actual
initial risk, gate applicability, original A/B and D requests/receipts,
proposals/comparison/selected/checkpoint/replay and delivery, protected
scene/literal/no-media/uncertain bypass, cost and actual known/unknown
work. Source-first independent adequacy labels, no inferred grades.
Blind mapping uses deterministic SHA256(plan hash + label + arm); verify
every proposal extraction against original actual response/checkpoint,
including A supplementary; no incorrect MT fallback. If assessor
unavailable return blind view + sealed mapping, Central grades. Report
prior v1 failures separately from v2; do not promote or extrapolate.
Lifecycle receipts for every actual acquisition/terminal/failure,
stage_completed distinct from gpu_restored; original input/registry/owner
checkout hashes and tracked status before/after. No raw media or full
visual wires/image base64 in archive, full wires only host-private,
redacted projection with exact original wire digest/frame commitments.
Private owner-only .tar.gz normalized regular 0600 members,
manifest.json {items:{name:{size,sha256}}}, all new receipts, plan/spec/keys,
private screening and assessment, actual verification logs, original
commands and friction. No duplication of old archives, bind hashes.
Return archive location/size/SHA256/manifest SHA256/counts.

Public privacy-screened only .handoff/issue-98/evidence/slice-4/:
README.md, admission.json, cohort.json, qualification-summary.json,
verification.json, preservation.json, commands.json, friction.yaml,
manifest.json; eight payload SHA/size commitments. Full producing
commit/tree/instruction blob; original prior archive commitments,
actual cumulative budget/attempts/errors, no private dialogue, keys,
IDs, paths, raw logs, frames, secrets or media. Remote issue/98 still
must equal STAGED_SHA before evidence-only commit; stage just listed
nine files, git diff --cached --check, commit "Record issue 98 identity
refinement evidence", non-force push HEAD:refs/heads/issue/98, read back
commit/parent/tree/ref/complete path inventory. STALE on changed remote
head, preserve evidence privately. No PR/merge/deploy/closure.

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

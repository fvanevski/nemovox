# Issue #116 Phase D — component realization and adaptive net utility

Operator authorization: #116 comment 7872838183. Accepted main 14874d49ebad450ca80dc19fd525bdbf4194bfed (tree c6155023f7e07f47dac18a8cda7a76fe3645fb13); draft PR #117; Phase C carrier 19308ebc52eb43012d74717e5b8fb33f1ad13591. Preserve historic Phase C NON-PROMOTE. One cohesive prospective candidate qualification; high-risk assurance, no merge/deploy/closure.

LOCAL_AGENT_PRIMARY=build (Antigravity, remote inference, native audio/visual inspection)
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
SOURCE_REMOTE_UPDATE=allowed (one consolidated non-force commit only for unambiguous in-scope integration fixes)
EVIDENCE_REMOTE_UPDATE=allowed (one public-safe evidence-only commit)
EVIDENCE_ROOT=.handoff/issue-116/evidence/phase-d/
EVIDENCE_PACKET_REQUIRED=yes
EVIDENCE_ARCHIVE_REQUIRED=yes
PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE=yes
PRIVATE_ARCHIVE_UPLOAD_REQUIRED=no
CENTRAL_REVIEW_ATTACHMENT_REQUIRED=yes
PR_OPEN_OR_UPDATE=forbidden
MERGE_DEPLOY_CLOSE=forbidden

Kickoff delivery is operator authorization for declared work. Mutable surfaces: isolated scratch/worktree, candidate branch only for bounded integration fixes and public evidence. Never modify production checkout/services/jobs/exports/models/configs, download models, expose credentials, use unrelated GPU resources, redesign behavior or weaken tests. Ordinary shell/path/env/config and unambiguous mechanical/integration fixes allowed; record exact diff and reason, re-run affected gate. Escalate semantic decisions, authority drift, weakened gates, unknown attempts, out-of-scope or irreversible actions, credential exposure; continue independent safe work. Remote movement=STALE. Negative result is valid completion, no favorable stochastic reruns.

## T1 Authenticate and qualify code
Launch in /workspace/nvidia-transcribe. Read AGENTS.md and verified instruction file. Native tools first, Antigravity if required uses rtk proxy raw commands and rtk proxy bash -c for compound commands, never bypass hooks. Serena/GitNexus targeted dependency navigation only; Probe supplemental. Reassert scratch/env after any admitted owner .env; no env dump. Replace STAGED_SHA with exact kickoff head; rebind variables per shell.

```bash
OWNER=/workspace/nvidia-transcribe
STAGED_SHA=<kickoff SHA>
BASE=14874d49ebad450ca80dc19fd525bdbf4194bfed
cd "$OWNER"
git remote get-url origin
git rev-parse HEAD
git rev-parse 'HEAD^{tree}'
git status --porcelain=v1
git ls-remote --heads origin refs/heads/issue/116 refs/heads/main
git fetch origin refs/heads/issue/116
test "$(git rev-parse FETCH_HEAD)" = "$STAGED_SHA"
git rev-parse "$STAGED_SHA^{tree}"
git rev-parse "$STAGED_SHA:.handoff/issue-116/phase-d.md"
git cat-file -e "$BASE^{commit}"
umask 077
ROOT="$(mktemp -d /workspace/nemovox-116-phase-d.XXXXXXXX)"
git worktree add --detach "$ROOT/candidate" "$STAGED_SHA"
git worktree add --detach "$ROOT/baseline" "$BASE"
cd "$ROOT/candidate"
test "$(git rev-parse HEAD)" = "$STAGED_SHA"
test "$(git -C "$ROOT/baseline" rev-parse HEAD)" = "$BASE"
PY="$OWNER/.venv-studio/bin/python"
RESOURCES="${NEMOVOX_MODEL_RESOURCES:-$OWNER/configs/model-resources.local.json}"
export PYTHONPATH="$ROOT/candidate/src:$ROOT/candidate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
test -x "$PY" && test -f "$RESOURCES"
"$PY" -c 'from pathlib import Path; import nvidia_transcribe; assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(Path.cwd()/"src")'
"$PY" -m compileall -q src tests .handoff/issue-116/phase-d-qualification.py
git diff --check
if "$PY" -m pytest -q -m "not gpu" tests/test_issue116_situational_acoustic.py tests/test_issue114_corrective_realization.py tests/test_recording_review.py > "$ROOT/tests.log" 2>&1; then rc=0; else rc=$?; fi
mkdir -p "$ROOT/run"
printf 'TEST_EXIT=%s\n' "$rc" > "$ROOT/run/test-receipt.txt"
cp "$ROOT/tests.log" "$ROOT/run/tests.log"
test "$rc" -eq 0
nvidia-smi
```

If BASE missing fetch admitted main ref and prove identity. If branch/main moved, STALE before inference. Central owns exact-head trusted CI. Capture before/after owner checkout, used job inputs/exports, resource config, service identity and GPU/resource lifecycle; no secret content. Preserve raw test receipt, full log privately. Model capacity admitted via existing lifecycle; never evict unrelated GPU services. Required: focused tests and source identities, raw hypothesis containment, same-owned span/gate, legacy visual route, replay. No execution until green tests.

## T2 Freeze prospective cases and source-only assessment
Four complete connected-unit windows, <=12 utterances each. D1_exposed = authenticated earlier Phase C audio diagnostic with residual/protected cases. D2_fresh_niche and D3_fresh_niche = natural audio-only or actual video with supported interval absence of source captions, fresh recordings (not D1), material ambiguity plus nearby protected/ambiguous cues. D4_fresh_ordinary = fresh ordinary video with positive/plausible caption availability. Fresh means no previous exposure to source interval or derivative; verify against prior evidence, report recording and interval exposure. Select first chronological eligible group in deterministically sorted (content SHA) admitted recordings using source only, not retained English or candidate outputs. At least two distinct fresh recordings. No fabricated absence, oracle nomination, answer keys or reference leakage. If genuine fresh inputs unavailable, mark BLOCKED; no relabeling or replacement with exposed cohort. Inspect selected source audio/frames with native tools and selective ffmpeg scratch extraction, source-only observations before English, grade source meaning per owner, confidence, ambiguity/protected status and extraction times/stream/hash. No raw media publication. If modality unavailable mark ungradable.

Create private spec.json windows array: label (exact names above), job_dir, mode (D1 historical derivative may use audio_only_caption_absent, other windows native_media), anchor_ids (source-only choice), batch_size=12. Use existing retained translated.contract.json, presentation.observations.json; no full re-recognition. Run prepare then finalize source-assessment.json in ROOT/run covering exact frozen owners. Seal source-only before any run; not read by model producer.

```bash
cd "$ROOT/candidate"
mkdir -p "$ROOT/run"
"$PY" .handoff/issue-116/phase-d-qualification.py prepare --head "$STAGED_SHA" --resources "$RESOURCES" --spec "$ROOT/spec.json" --root "$ROOT/run"
sha256sum "$ROOT/run/freeze.json" "$ROOT/run/source-assessment.json"
```

## T3 One actual matched production qualification
Accepted main baseline separate process/worktree; revised control (no independent challenger); revised candidate (adaptive automatic route). Same input, primary and actual media; original requests and complete selected allocations. Candidate independent path uses CPU only; isolates hypotheses from ordinary supplementary generation/comparison; actual partition gated by same target/timing/literal independent reading; active partition only can expose raw hypotheses to repair/assessment. Legacy ordinary visual route retained. No oracle requests; record unchanged-proposal nomination misses, no fabricated coverage. Caps 4 windows, 12 target IDs/window, 180 total text calls, 12 acoustic acquisitions, 2400s wall, at safe arm boundaries (settle and retain in-flight atomic arm when cap crossed, no next arm). No rerun after execution intent or unknown attempt.

```bash
cd "$ROOT/candidate"
if "$PY" .handoff/issue-116/phase-d-qualification.py execute --head "$STAGED_SHA" --resources "$RESOURCES" --root "$ROOT/run" --base-root "$ROOT/baseline" > "$ROOT/run/producer.log" 2>&1; then rc=0; else rc=$?; fi
printf 'PRODUCER_EXIT=%s\n' "$rc" > "$ROOT/run/execution-receipt.txt"
test "$rc" -eq 0
```

Required: original checkpoint/report/selected allocations all arms, zero-call resume, replay and deferred validation, immutable source/primary/ownership, no independent hypotheses in ordinary proposals/comparators, H2 literal/owner/interval and digest proof, no GPU swap for independent challenger, preserve actual normal MOSS swaps separately. No full episode rerender or deployment; selective production review and validation not fresh end-to-end physical delivery proof.

## T4 Prospective net-benefit and handback
Grade all complete owned allocations, not only changed cues, against sealed direct source assessment. Blind arm order using SHA256(freeze digest + owner ID + arm), retain key separately, no grade alteration after reveal. Material severity: minor/equivalent 0, material 3, consequential 6 (truth inversion, entity/polarity/speech act, substantive loss); ungradable separate, not positive. Calculate severity-weighted gain minus loss relative to main AND revised control, count severity and category, attributable acoustic gains separately from stochastic drift or uncertain causes. Report D1 exposed separately, D2/D3 fresh niche individually and pooled, D4 ordinary, observed coverage, misses, false triggers, abstentions, admissions, selected repairs, protected outcomes, cost per arm/window/win. Never count a hypothesis as gain.

Decision rule (predeclared): hard integrity, source/ownership, replay/resume, privacy, lifecycle, no newly generated non-diegetic tags, raw independent exposure containment and exact-head CI/review are mandatory. Global hygiene (reason bound, meta-tag guard) disposition separately from guarded feature. Guarded-auto niche requires positive fresh weighted net versus main and revised control and >=1 source-supported attributable material gain in eligible fresh cases, no repeated consequential harm from same integration boundary. Isolated stochastic losses weighted, not individually categorical vetoes. D4 loss beyond -3 is reason to revise global perturbation, not to suppress independently supported niche. Incremental median elapsed per eligible fresh window <=30s and cumulative <=90s versus revised control; candidate independent path no MOSS reload. Costs/thresholds prospective provisional campaign bounds, not global app thresholds. Sparse/no triggers or no attributable gain => promising/inconclusive, no claim of demonstrated benefit. Evaluate each component for always-on, guarded auto, revise, defer. No after-the-fact answer-based eligibility, no retroactive Phase C pass. No new tuning in this campaign.

Required evidence matrix: T1 code correctness -> focused tests/CI exact SHA, public counts/private logs; T2 novelty/source meaning -> frozen source assessment and extraction receipts, private; T3 causal route/integrity -> full arm checkpoints and actual selected output, original request/schema/response, replay/resume; private; paired host/Studio preservation and cost; T4 net utility -> blind grades/key, per-owner contrasts and costs private; aggregate public. Preserve actual before/after SHA identity (jobs, exports, source media, config, repo), resource acquisition/release and GPU peak, producer status; no unverified PASS. Put test-receipt.txt, host-preservation.json, host-cost.json, friction.yaml, decision-grades.json (including blind key privately), execution-receipt.txt in ROOT/run. Pack and attach exact private archive (manifest and all parts, no media/weights/secrets). Inspect export for credential leakage and reversible sensitive tokens; if secret-bearing log or checkpoint is discovered, preserve raw host-private, omit from attachment with explicit omission receipt and safe redacted projection; never expose credentials. No private data on GitHub. Public aggregate summary and manifest only, no dialogue/translations/paths/job IDs or raw IDs. Verify membership, SHA and completeness.

```bash
cd "$ROOT/candidate"
"$PY" .handoff/issue-116/phase-d-qualification.py pack --root "$ROOT/run" --out "$ROOT/central-readable"
tar -C "$ROOT" -czf "$ROOT/phase-d-private.tar.gz" central-readable
chmod 600 "$ROOT/phase-d-private.tar.gz"
sha256sum "$ROOT/central-readable/manifest.json" "$ROOT/phase-d-private.tar.gz"
```

One consolidated non-force fix commit if required, then one optional sanitized evidence-only commit; exact parent before each, remote readback and changed paths after each. If code changes, bind execution to changed source and re-run affected tests; never claim prior execution on changed code. Return COMPLETE (including negative), PARTIAL, BLOCKED or STALE; actual SHA/tree/blob, criterion PASS/FAIL/BLOCKED, exact deviations/diff/reasons, commits/readback, evidence paths/hash/attachments, residuals. No new PR/merge/deploy/close.

Canonical friction, empty form:
```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```
For nonempty events include scenario, requested_shape, effective_shape, rewrite_provenance, event_kind, execution_effect, correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate; preserve all recovered deviations, redactions and requested/effective commands.

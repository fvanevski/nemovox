# #116 / slice 2 — single source-first adjudication refinement

Accepted base remains 14874d49ebad450ca80dc19fd525bdbf4194bfed (tree c6155023f7e07f47dac18a8cda7a76fe3645fb13). Prior tested head 253addfa8625a4e02f6b7c03366ff727eba06981; evidence carrier a2a0b12c97ae121d8c8c1a4baf3f7a52fae86993. Consume the Central adjudication at issue #116 comment 7860747191: original Phase A did not qualify (25/30 citation rejects, no matched pair; protected P03 regression); offline citation repair alone is not a pass. No PR, no active parent gate. This is the final single diagnostic refinement, not Phase B/C or production implementation. Operator handing over the kickoff explicitly authorizes declared tasks and ordinary in-scope mechanical repair; do not request repeat approval.

LOCAL_AGENT_PRIMARY=build (Antigravity, actual native audio/image inspection)
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
SOURCE_REMOTE_UPDATE=allowed (only phase-a-refinement.py, phase-a-refinement-review.py, tests/test_issue116_source_first.py; one consolidated non-force commit if needed)
EVIDENCE_REMOTE_UPDATE=allowed (one public-safe evidence-only commit)
EVIDENCE_ROOT=.handoff/issue-116/evidence/slice-2/
EVIDENCE_PACKET_REQUIRED=yes
EVIDENCE_ARCHIVE_REQUIRED=no
PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE=yes
PRIVATE_ARCHIVE_UPLOAD_REQUIRED=no
CENTRAL_REVIEW_ATTACHMENT_REQUIRED=yes
PR_OPEN_OR_UPDATE=forbidden
MERGE_DEPLOY_CLOSE=forbidden

No production mutation, source reconstruction writeback, new policy, format/schema changes, novel model/download, deployment, PR, merge or closure. Fix actual routine execution errors, host bindings and unambiguous mechanical integration defects within the declared scripts only. No test weakening or semantic decisions. Record exact diff and rerun affected preflight before inference. Stop affected line for authority drift, uncertainty of native request, semantic/design decision, resource scope conflict, secret exposure, or out-of-scope mutation; continue independent safe preservation/assessment. Remote movement=STALE. No replay of reserved/attempted operations, including after process interruption. Negative result is valid complete diagnostic evidence.

## T1 — Authenticated prior inputs, isolated execution

Launch /workspace/nvidia-transcribe. Read AGENTS.md and verified instruction object in full. Native tools first; in Antigravity if required use rtk proxy for raw commands, including initial git reads; compound shell only admitted rtk proxy bash -c, no hook bypass. Preserve full native producer exit, not filtered output. Serena/GitNexus only targeted dependency or semantic navigation, Probe supplementary. Rebind variables in each shell; source admitted owner .env only if needed then reassert all scratch/output/env values; no env dump.

```bash
OWNER_REPO=/workspace/nvidia-transcribe
BRANCH=issue/116
STAGED_SHA=<exact kickoff head>
cd "$OWNER_REPO"
git remote get-url origin
git rev-parse HEAD
git rev-parse 'HEAD^{tree}'
git status --porcelain=v1
git ls-remote --heads origin refs/heads/issue/116
git fetch origin refs/heads/issue/116
test "$(git rev-parse FETCH_HEAD)" = "$STAGED_SHA"
git rev-parse "$STAGED_SHA^{tree}"
git rev-parse "$STAGED_SHA:.handoff/issue-116/slice-2.md"
umask 077
SCRATCH_ROOT="$(mktemp -d /workspace/nemovox-116-refinement.XXXXXXXX)"
git worktree add --detach "$SCRATCH_ROOT/target" "$STAGED_SHA"
TARGET_WORKTREE="$SCRATCH_ROOT/target"
cd "$TARGET_WORKTREE"
test "$(git rev-parse HEAD)" = "$STAGED_SHA"
git status --porcelain=v1
PY="$OWNER_REPO/.venv-studio/bin/python"
MODEL_RESOURCES="${NEMOVOX_MODEL_RESOURCES:-$OWNER_REPO/configs/model-resources.local.json}"
export PYTHONPATH="$TARGET_WORKTREE/src:$TARGET_WORKTREE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
test -x "$PY" && test -f "$MODEL_RESOURCES"
"$PY" -c 'from pathlib import Path; import nvidia_transcribe; assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(Path.cwd()/"src")'
"$PY" -m py_compile .handoff/issue-116/phase-a-refinement.py .handoff/issue-116/phase-a-refinement-review.py tests/test_issue116_source_first.py
"$PY" -m pytest -q -m "not gpu" tests/test_issue116_phase_a.py tests/test_issue116_source_first.py
nvidia-smi
```

If pytest absent, run both staged stdlib unittest files directly. Central ran both (9 methods) in scratch source projection; actual production imports and GPU not centrally checked. Use prior exact known internal packet path from handback; if absent use bounded lookup only:
```bash
for p in /workspace/nemovox-116-phase-a.*/central-readable/manifest.json; do
  test -f "$p" || continue
  if test "$(sha256sum "$p" | cut -d' ' -f1)" = dc51f12d048f62669946ca32824ed418d34301d42556b5c1561ea90164ad43c0; then
    printf '%s\n' "$p"
  fi
done
```
Bind PACKET to authenticated directory, JOBROOT/MEDIA to same prior authenticated job paths (job request, prior host preservation; not title matching), export roots to previous baseline and actual exports.json. Authenticate current source-media SHA, job inventory and existing export hashes, owner ref/tree/status; verify prior source-only seal and baseline delivery. Existing original crop files if retained verify each crop against prior acoustic receipt; no new exposed recording decode, MOSS, challenger or visual inference. Prior actual sealed source-first keys authenticated and reused, not regraded from candidate summaries. Reference text/keys never in prompts. Keep source, export, job, owner and previous packet/campaign read-only; record before/after. Review model runtime must match exact previous resource and installation fingerprints. No new endpoint/model or resource changes. Use existing lifecycle, no eviction outside its ownership.

```bash
CAMPAIGN="$SCRATCH_ROOT/campaign"
"$PY" .handoff/issue-116/phase-a-refinement.py prepare --head "$STAGED_SHA" --packet "$PACKET" --root "$CAMPAIGN"
```
Done: imported source and tests, exact prior manifest and constituent digests, prior freeze/source-first/B seal, before preservation, owner/runtime admission. Cam root must be absent pre-prepare.

## T2 — Prospective unexposed check, without new full recording job

Exposed cohort fixed S01–S10 and P01–P03. For a limited prospectively unexposed check use ONE already completed authenticated Mandarin→English production job from a different series/recording family, not previously used in #97/#99/#112/#114/#116 development, audit, review or model tuning. Require existing verified source/media/job provenance and delivered ASS/SRT; prefer same admitted producing main commit. Select earliest completed eligible job (tie stable job ID); inspect available job metadata and prior review histories without reading candidate outputs. Record enumeration, eligibility/exclusions and exposure uncertainty in novel-eligibility.json; if no defensibly eligible existing job, mark novel BLOCKED with reason and execute exposed cohort alone. Do not launch production job or expand evidence search. Source-first observations must precede opening English baseline. Current host agent is independent of candidate model but not blinded to overall campaign; report limitations. No reference subtitles needed or exposed.

Bind NOVEL_JOB and NOVEL_MEDIA from admitted existing job, hash actual source bytes, verify exact selected stream and full production provenance using retained job evidence; no path/episode guesses. Capture full job and exports inventories and exact producer/commit and media hashes; create novel-job-before.json via phase-a.inventory (same format as existing job-before). The survey script produces complete owner rows from native/translated contracts and a source-only projection covering at most 24 evenly spaced eligible owners. Use only novel-source-survey.json initially; do not open novel-survey.json until source observations sealed. Owner eligibility is complete contiguous native/translated identity, allocated nonempty English and window <=24s. If fewer eligible, assess all; no replacement or second job. 
```bash
"$PY" .handoff/issue-116/phase-a-refinement.py survey --job "$NOVEL_JOB" --out "$CAMPAIGN/novel-survey.json"
```
For all sampled owners in chronological order, use selective source-only PCM clips, and stills only where material disambiguation warrants it, via Antigravity native read_file. Verify actual modality support. Derive START and DURATION from exact window sample indices /16000, AUDIO_GLOBAL from recording.selected stream (global index), FRAME_SEEK inside actual interval; choose fresh scratch filenames per case:
```bash
ffmpeg -nostdin -v error -i "$NOVEL_MEDIA" -ss "$START" -t "$DURATION" -map "0:$AUDIO_GLOBAL" -ac 1 -ar 16000 -c:a pcm_s16le "$SCRATCH_ROOT/assessment-clip.wav"
ffmpeg -nostdin -v error -ss "$FRAME_SEEK" -i "$NOVEL_MEDIA" -map "0:$VIDEO_GLOBAL" -frames:v 1 "$SCRATCH_ROOT/assessment-frame.png"
sha256sum "$SCRATCH_ROOT/assessment-clip.wav" "$SCRATCH_ROOT/assessment-frame.png"
```
Only extract still if needed. Record requested vs observed interval, source audio stream, actual sample/frame media identity, modality read receipt and limitations. Source first: seal novel-source-observations.json BEFORE opening existing English, with source propositions, ambiguity, entity spelling uncertainty, speaker/agency/polarity and evidence per surveyed row. Then open baseline and compare actual delivered owner mapping; write novel-baseline-delivery.json and novel-source-first.json with source-only seal, original per-row observations and baseline label rationale. Classify each sampled row suspect (clear consequential lexical/native discrepancy reflected in English), protected (actual materially adequate English), other (not target lexical mechanism), or unresolved (insufficient independent evidence). Labels exhaustive and in survey order. Select first 3 suspect and first 3 protected; no post-output substitutions. If insufficient or ambiguous identity/exposure, report BLOCKED and do not create novel-plan.json. No new inference for screening. If sufficient, create novel-plan.json with exactly keys job (absolute admitted job path), media (absolute source path), media_sha, source_first_sha (novel-source-first.json SHA), baseline_delivery_sha, labels (array matching survey order). Source-only keys and actual baseline delivery are private and never sent to candidate. Preserve cryptographic seal and sample selection audit. Existing producer performs 6 bounded additional PCM crops max 144 seconds, one independent batch and 6 MOSS calls; no additional visual model calls. None for exposed. 
Done: novel stratum frozen before any new model request, or explicit novel blocker preserved separately. No broader generalization from 6 owners, no full issue #116 final validation substitute.

## T3 — Execute one matched refinement

```bash
cd "$TARGET_WORKTREE"
if "$PY" .handoff/issue-116/phase-a-refinement.py execute --head "$STAGED_SHA" --job "$JOBROOT" --media "$MEDIA" --resources "$MODEL_RESOURCES" --packet "$PACKET" --root "$CAMPAIGN" > "$SCRATCH_ROOT/execution.log" 2>&1; then rc=0; else rc=$?; fi
printf 'PRODUCER_EXIT=%s\n' "$rc" > "$CAMPAIGN/execution-receipt.txt"
```
Use real producer exit; no replay if execution-intent exists. 13 (+6 only if valid prospectively frozen) matched T/A pairs; stage 1 source-only interpretation and exact native/acoustic citations (native required for every owned row; allowed IDs exact enum), stage 2 complete coherent ordered English using frozen own reading with same native context and paired incumbent/primary, stage 3 existing #114 typed assessment schema and reducer against actual incumbent (no generated rationale in assessment, no physical eligibility; exact no-op skips stage 3). T has native only, A same native plus previously settled/novel acoustic hypotheses; source interpretation has NO incumbent, primary, reference, evaluator keys or previous response. Same arm controls all stages (greedy, 4096 output inclusive thinking, 1024 thinking, 180s timeout, no verified recovery). Maximum 78 exposed + 36 novel =114 text attempts, no AV replay, one execution; soft 6h wall ceiling between requests and novel crop calls. Do not kill an unknown live request solely for wall. Preserve actual native journal, request/response/log hashes, owner/crop receipts and all invalid/unavailable states. No treating invalid/missing as successful incumbent fallback; exact no-op is distinct. Native journal remains private original; projection must retain physical attempt diagnostics. Record actual costs, GPU 1s sampling, peak, lifecycle release, model and worker identity. If novel acquisition fails unresolved, stop native line; preserve completed safe artifacts. No production render or eligibility claim; existing B actual delivery is historical unchanged; diagnostic allocation comparisons not physical assessment.

Done: all applicable arm stages settle with typed outcomes or explicit missing/unknown, actual request identity and exactly one physical attempt per dispatched text stage. Runtime/config drift or failed execution is not mechanism pass.

## T4 — Independent source-first blind adjudication

```bash
"$PY" .handoff/issue-116/phase-a-refinement-review.py blind --root "$CAMPAIGN"
```
Use source-first keys and reading-options.json first, independently grade support of source interpretation without reading English outputs, request text, response rationale or reading-key.json. Output reading-grades.json {case:{label:{meaning:0|1|2|null,reason:string}}}; 2 materially adequate, 1 material omission/defect with useful partial core, 0 substantially unusable/contradictory, null source evidence insufficient. Seal grades before English assessment. Then independently grade blind-options.json complete English allocations, B may be recognizable; do not open blind-key.json or model assessment before seal. Identical allocations deduplicated. Grade blind-grades.json {case:{label:{meaning:0|1|2|null,exact_lexical:"supported"|"unsupported"|"unresolved"|"not_applicable",consequential_harm:"yes"|"no"|"unknown",reason:string}}}. Harm = newly introduced consequential wrong proposition or loss vs actual incumbent, including protected controls; assess actual source, not mere plausibility; distinguish known lexical from supported meaning. If needed use existing host-private clips or selective assessment-only extracts from exact source, not external answer text. Seal both via sha256sum. 
```bash
"$PY" .handoff/issue-116/phase-a-refinement-review.py summarize --root "$CAMPAIGN"
```
Decision criteria frozen: exposed complete 13 evaluable selected matched pairs, >=2 independently source-supported material A-over-T gains, net positive, >=1 A-over-B gain, zero selected consequential harm/unknown or reductions vs B across all arms. Novel complete 6 matched pairs, >=1 A-over-T gain, net positive, >=1 A-over-B gain, same safety. Report raw harms/unknown separately even if selector rejects them; never turn original failed gate into pass. Analyze reading vs raw realization vs selected outcome, specifically source support, preservation or suppression, protected controls, exact lexical uncertainty, measured cost; selected-path direction signal is not qualification of raw mechanism or confirmation of concealment causality (historical old A different prompt/schema/selection, not clean ablation). Do not call gains merely for lexical similarity, incidental fluency, or confidence words. If matched evidence missing, blocked/inconclusive; no tuning/resampling. A favorable signal on exposed alone does not establish generalization. Full Phase B/C only after Central adjudication including original issue criteria; no local redesign.

## T5 — Preserve and hand back

| Required criterion | Artifact / actual observation | Binding | Privacy |
|---|---|---|---|
| T1 input/tests | prior manifest, freeze/source-first/B, prior-identity, test receipt, host preservation | exact head/tree/blob, prior digests, import and real exits | public aggregates/private originals |
| T2 prospective check | eligibility, source-only survey/seal, exhaustive labels, actual baseline, plan, provenance and novel before/after or blocker | immutable media, producer/job, frozen owners, observed source receipts | private |
| T3 execution | request, projected response, wire proof, stage readings, candidates, decision, selected, terminal, cost | exact per-arm source/channel/owned IDs, native one-attempt proof, same reviewer, no replay | private |
| T4 assessment | blind options and keys, both sealed grades, comparison, independent source corroboration | raw vs selected vs B; exposed vs novel; protected | private |
| T5 custody | original/novel job/export/media/checkout before/after, actual exit/friction, manifest | before→after same hashes and source, complete packet, omitted artifacts/reasons | public safe summary/private originals |
| Supporting | retained raw media, original native journal/raw reasoning/checkpoints | host-only raw hashes, original artifact identity | host-private never attach raw media or secrets |

Write host-preservation.json, host-cost.json, test-receipt.txt, friction.yaml, execution-receipt.txt. Reconcile all originals and novel job/export/media even after failure. Keep previous artifact originals and new raw logs outside Git. Before pack, supplement any needed evidence with bounded UTF-8 projection including source extraction receipts and prior original digests; if private raw paths or secrets appear, redact with explicit original SHA, projected SHA and limitation. Preserve real omitted/unknown artifacts. 
```bash
"$PY" .handoff/issue-116/phase-a-refinement-review.py pack --root "$CAMPAIGN" --out "$SCRATCH_ROOT/central-readable"
```
Check manifest and every part/index hash/bytes, ordered reconstruction, artifact original/projected digests, privacy, max 140000 bytes UTF-8 mode 0600. If preflight blocked, generate minimal private blocker packet without fabricated artifacts. Attach ALL exact files in central-readable next message; no binary media/archive, secrets or private source dialogue on branch. Public-safe evidence-only summary.json and manifest.json under .handoff/issue-116/evidence/slice-2/ with aggregate gates, costs, test exits, tested SHA, private manifest SHA, missing artifact classes, no private media title/path/ID, dialogue, keys, raw logs or thoughts. 
```bash
git -C "$TARGET_WORKTREE" diff --check
git -C "$TARGET_WORKTREE" ls-remote --heads origin refs/heads/issue/116
git -C "$TARGET_WORKTREE" rev-parse HEAD
# Exact remote == local parent required before write.
git -C "$TARGET_WORKTREE" add .handoff/issue-116/evidence/slice-2/summary.json .handoff/issue-116/evidence/slice-2/manifest.json
git -C "$TARGET_WORKTREE" diff --cached --check
git -C "$TARGET_WORKTREE" diff --cached --stat
git -C "$TARGET_WORKTREE" commit -m "Record issue 116 source-first refinement evidence"
git -C "$TARGET_WORKTREE" push origin HEAD:refs/heads/issue/116
git -C "$TARGET_WORKTREE" ls-remote --heads origin refs/heads/issue/116
```
No force/rebase/retry ambiguous push. Mechanical fix commit only permitted paths, one consolidated non-force commit pre-inference, same parent and readback proof. Handback exact head/tree/blob, tested source and distinct carrier, per-T PASS/FAIL/BLOCKED, COMPLETE/PARTIAL/BLOCKED/STALE, raw/selected/reading outcomes and separate cohort disposition, each deviation/diff/reason, costs and preservation, residuals. Include EVIDENCE_PACKET_REQUIRED, GITHUB_EVIDENCE_ROOT, GITHUB_EVIDENCE_COMMIT, TESTED_SOURCE_SHA, EVIDENCE_REQUIRED_ARTIFACTS, EVIDENCE_INCLUDED_ARTIFACTS, EVIDENCE_MISSING_ARTIFACTS, EVIDENCE_PRIVACY_CHECK, EVIDENCE_INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED=no, PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE=yes, PRIVATE_ARCHIVE_UPLOAD_REQUIRED=no, CENTRAL_REVIEW_ATTACHMENT_REQUIRED=yes, exact private file count/paths/hashes and manifest SHA. REQUIRED OPERATOR ACTION: Attach every verified plain-text file from the actual central-readable directory to next Central message.

## Canonical friction return (GHDEV-10)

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

Empty form:
```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```
Return full canonical form, including successful corrections/annotations and COMMANDS_MATCH_HANDOFF. Never reset friction because eventual execution passed. End at this single refinement decision boundary.


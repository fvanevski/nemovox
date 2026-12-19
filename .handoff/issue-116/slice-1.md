# Issue #116 / slice 1 — localized recoverability qualification (Phase A)

Authority: #116, accepted base main 14874d49ebad450ca80dc19fd525bdbf4194bfed / tree c6155023f7e07f47dac18a8cda7a76fe3645fb13; main Verify 50398338222. Related #112/#114 closed, no active parent/release gate. This is the first and complete exposed-cohort diagnostic slice; B/C are conditional Central decisions, not local implementation. No production changes staged. No prior qualification handback under #116; the previously authenticated audit/supplement are exposed diagnostic inputs, not independent grading evidence. Handoff authorizes reasonable necessary in-scope host execution and bounded repair; no repeated authorization required.

LOCAL_AGENT_PRIMARY=build (Antigravity, ordinary integration/host execution, remote inference; native audio/image inspection required).
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
SOURCE_REMOTE_UPDATE=allowed (only the three staged scripts/test paths below; one consolidated non-force commit for faithful mechanical corrections before execution)
EVIDENCE_REMOTE_UPDATE=allowed (one public-safe evidence-only commit under .handoff/issue-116/evidence/slice-1/)
EVIDENCE_ROOT=.handoff/issue-116/evidence/slice-1/
EVIDENCE_PACKET_REQUIRED=yes
EVIDENCE_ARCHIVE_REQUIRED=no
PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE=yes
PRIVATE_ARCHIVE_UPLOAD_REQUIRED=no
CENTRAL_REVIEW_ATTACHMENT_REQUIRED=yes
PR_OPEN_OR_UPDATE=forbidden
MERGE_DEPLOY_CLOSE=forbidden

No new production code, schema, policy, model, service, downloads, APIs, endpoint overrides, external eviction, fixture expectation changes, candidate promotion or production job mutations. Private artifacts are strictly outside Git. Escalate changed semantics/authority, ambiguous behavior, required additional resources, safety/integrity failures, moved remote, secret exposure or out-of-scope actions; continue independent safe evidence collection. Routine execution/quoting/environment paths and unambiguous faithful mechanical defects may be corrected, without bypassing tests, source/runtime ownership or budget. Record all actual deviations and exact diff. If a fix changes tested source, establish the new exact authorized SHA and rerun invalidated pre-inference checks; no edits to manufacture passing outcomes, no replay of an attempted native operation. A negative result is complete diagnostic evidence, not a failed handoff. Do not open a PR.

## T1. Exact source, private input and host admission

Verify launch directory /workspace/nvidia-transcribe and authenticated origin fvanevski/nemovox. Read AGENTS.md and this complete file from the branch object verified against the kickoff head/tree/blob. The kickoff provides STAGED_SHA and its tree; do not infer them from mutable branch state. Use known native tool instructions and actual current permission; initial shell route in Antigravity previously required RTK raw passthrough, so if currently required use `rtk proxy <command...>` including initial Git/identity reads. For compound Bash use `rtk proxy bash -c '...'` only when admitted, not a guard bypass. Native raw commands when admitted. Keep full output, no compressed evidence substitutes. Native file reads first; Serena/GitNexus only for a genuinely needed semantic/dependency question; Probe optional supplementary search. No delegated reasoning loops. No special typed OpenCode gateway in this slice.

Agent preparation (actual Bash shell, launch workdir /workspace/nvidia-transcribe, substitute kickoff values; record requested/effective shapes):
```bash
OWNER_REPO=/workspace/nvidia-transcribe
STAGED_SHA=<kickoff-exact-head>
BRANCH=issue/116
cd "$OWNER_REPO"
git remote get-url origin
git rev-parse HEAD
git rev-parse 'HEAD^{tree}'
git status --porcelain=v1
git ls-remote --heads origin refs/heads/issue/116
git fetch origin refs/heads/issue/116
test "$(git rev-parse FETCH_HEAD)" = "$STAGED_SHA"
git rev-parse "$STAGED_SHA^{tree}"
git rev-parse "$STAGED_SHA:.handoff/issue-116/slice-1.md"
umask 077
SCRATCH_ROOT="$(mktemp -d /workspace/nemovox-116-phase-a.XXXXXXXX)"
git worktree add --detach "$SCRATCH_ROOT/target" "$STAGED_SHA"
TARGET_WORKTREE="$SCRATCH_ROOT/target"
test "$(git -C "$TARGET_WORKTREE" rev-parse HEAD)" = "$STAGED_SHA"
git -C "$TARGET_WORKTREE" status --porcelain=v1
```
Keep root; no pre-clean, destructive reset, or reuse of unknown paths. Scratch includes candidate worktree and separate private campaign/shareable directories (not within worktree). On shell reinvocations rebind actual values; do not rely on prior shell variables. Source actual approved owner .env only if established prior runtime uses it, then reassert scratch/worktree variables and candidate imports; no env dump. Use host .venv-studio/bin/python (or the previously admitted dedicated orchestration interpreter if that path differs) and exact current resource config: NEMOVOX_MODEL_RESOURCES if set by admitted environment, otherwise owner configs/model-resources.local.json. No example substitute. Check actual installed assets/offline configuration and GPU, owned unit/capacity under repository manager; no unrelated service change. Private config/paths not in Git or hosted-agent text. Commands from candidate root:
```bash
cd "$TARGET_WORKTREE"
PY="$OWNER_REPO/.venv-studio/bin/python"
MODEL_RESOURCES="${NEMOVOX_MODEL_RESOURCES:-$OWNER_REPO/configs/model-resources.local.json}"
test -x "$PY" && test -f "$MODEL_RESOURCES"
export PYTHONPATH="$TARGET_WORKTREE/src:$TARGET_WORKTREE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
"$PY" -c 'from pathlib import Path; import nvidia_transcribe; assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(Path.cwd()/"src")'
nvidia-smi
"$PY" -m py_compile .handoff/issue-116/phase-a.py .handoff/issue-116/phase-a-review.py tests/test_issue116_phase_a.py
"$PY" -m pytest -q -m "not gpu" tests/test_issue116_phase_a.py
```
Retain real exit and output (redirect to private file or capture producer exit before any tail/tee). Existing main Verify succeeded; no final full repo Verify delegated because no production/control-plane changes; Central verifies candidate final integration later. If pytest unavailable use the staged stdlib unittest file directly, retain actual command; do not install into unrelated env. Central compiled these scripts and ran the four unittest methods including six negative subcases and blind/pack comparison in a detached scratch source projection; full repository import/GPU not qualified centrally.

Locate the actual prior supplementary private packet by exact manifest digest, not by matching episode name. It is the existing /workspace/*supplement*/central-readable/manifest.json reported in the preceding audit handback. Bounded host-only lookup:
```bash
for p in /workspace/*supplement*/central-readable/manifest.json; do
  test -f "$p" || continue
  if test "$(sha256sum "$p" | cut -d' ' -f1)" = 4a5666944cd411233ac9e4ddabf367b5b41880bbba2cfa3e5075ae1580d11b22; then
    printf '%s\n' "$p"
  fi
done
```
Exactly one matching manifest (or identical copies select the known prior path); bind PACKET to parent. Use manifest identities to bind JOB_ID; resolve job from actual NEMOVOX_STUDIO_JOBS or prior exact job path default owner outputs/studio/jobs. Do not print actual private paths to Git. Derive MEDIA from authenticated job request.source.value / retained audit actual source path. Resolve export directory from actual job exports.json and retained identity/preservation witness, not a guessed filename. Authenticate job completed/source stream and all relevant existing hashes; retain before/after inventories of original job, export and media. Existing supplement includes both formats' exact digest, identity and original sealed audio/visual observations. Reuse previous qualified assessment where its case and source identity match; verify original extraction receipts, not mere agent summary. Preserve owner checkout ref/tree/status before/after. If no exact private packet, stop affected work and return typed blocker, not substitute another episode. No operator preparation for host-resolvable paths.

Done: exact object/branch and import proof; focused tests pass; authenticated packet, job/media and config/runtime admission; GPU/lifecycle no external mutation. No inference yet.

## T2. Freeze complete cohort and source-first grading

Use the Central-authored producer from candidate root. The prepare call validates packet members, prior job artifact hashes, immutable native source contract, actual connected selected-unit ownership (not position), complete owner allocations, source/timing/speaker correspondence, model resource identities, all 13 case IDs, fixed 1s window padding and bounded PCM geometry. No reference text or prior assessment is projected into model context. Source-only context is four neighboring occurrences on each side, complete owner; all matched experimental arms receive the exact same native context, primary MT and selected incumbent. Historical B is authenticated actual delivery, not a new model run. Fixed AV subset is three exposed plausibly differentiating scene/writing cases and one protected confusable scene control, selected prospectively from prior source-only observations. Reuse matching previously acquired receipt only if full provider identity, request, frame correspondence and validity match (otherwise use the staged provider). The fixed experimental request is a new matched diagnostic, not a production override. No answer-labelled reference subtitle or previous assessor text enters generation.

```bash
CAMPAIGN="$SCRATCH_ROOT/campaign"
"$PY" .handoff/issue-116/phase-a.py prepare --head "$STAGED_SHA" --job "$JOBROOT" --media "$MEDIA" --resources "$MODEL_RESOURCES" --root "$CAMPAIGN" --packet "$PACKET"
FREEZE_SHA="$(sha256sum "$CAMPAIGN/freeze.json" | cut -d' ' -f1)"
```
Campaign leaf must be absent before prepare. Record freeze receipt and inspect actual cohort/limits. Capture before inventory of original export root with the same relative paths, byte counts and hashes (Python phase-a.inventory(root) or equivalent); verify all export file commitments against retained identity. Write campaign/baseline-delivery.json with actual B delivered SRT/ASS relevant owner event mappings, original file hashes, exact event text/timing, ownership join and uncertainty privately; do not infer delivery from selected text. Capture baseline/model admission GPU snapshot (32GiB physical capacity, no eviction; use actual stage configured minima). CPU worker batch 13 crops; up to 13 supplementary MOSS calls; 13 T + 13 A + 4 AV, at most 30 text requests each max 4096 output, 1024 thinking, greedy, 180s timeout, no retry; at most 4 existing visual acquisitions, six frames each, 3072 output cap including 1024 thinking, same owned resource. No production quotas expanded. 6h elapsed prospective wall ceiling checked between work units; never kill an owned live attempt solely to enforce a soft wall; let it settle and stop further work. Existing native worker admission/timeouts govern actual physical run. Record cap totals (text<=122880 and visual<=12288 output tokens; actual prompt/cached/answer/reasoning counts separately), elapsed time, GPU device-wide peak and owned release, ASR and CPU timings. Use nvidia-smi sampling during the native run (1s cadence, scratch private, stop only own sampler afterwards); no timeout wrapper that would kill uncertain model work. Review installation identity frozen before execution. No inference in preparation.

**Source-first freeze:** before any candidate generation use prior sealed source-only observations for all 13 cases and verify extraction receipts/media binding and coverage. Prepare `$CAMPAIGN/source-first.json` mapping case -> original observation seal commitment, direct audio/visual coverage and material propositions (actor/recipient, action/speech act, polarity, entity/count, chronology as applicable), allowed interpretations, uncertain exact wording, protected propositions, prior exposure and evidence basis. Do not copy later candidate summaries as grading truth. Where needed, use existing host-private audio/stills or selectively extract additional *assessment-only* clips/stills from exact stream and interval in private scratch; verify actual modality support using Antigravity read_file on WAV/images. Example from candidate cwd, using frozen timestamps and global stream:
```bash
ffmpeg -nostdin -v error -i "$MEDIA" -ss "$START" -t "$DURATION" -map "0:$AUDIO_GLOBAL" -ac 1 -ar 16000 -c:a pcm_s16le "$SCRATCH_ROOT/assessment-clip.wav"
ffmpeg -nostdin -v error -ss "$FRAME_SEEK" -i "$MEDIA" -map "0:$VIDEO_GLOBAL" -frames:v 1 "$SCRATCH_ROOT/assessment-frame.png"
sha256sum "$SCRATCH_ROOT/assessment-clip.wav" "$SCRATCH_ROOT/assessment-frame.png"
```
Use fresh names, verify timestamps/stream/duration independently, no fake exact seek PTS (requested vs observed). Write campaign/extraction-receipts.json for reused/new relevant extraction receipts. Source-first observations, extracted sample coordinates/receipt, modality read success, ambiguities, and SHA seal must be retained privately. Source-first is diagnostic exposed, not novel or independent from development exposure. If unable to assess actual lexical truth, mark unresolved, never force reference spelling. Use qualified source-language assessment by the host agent independent of the candidate Qwen model. No external subtitles/answer leakage.

Done: actual frozen case/owner/crop identities, baseline comparison, source-first rubric sealed before any candidate, resource envelope and protected controls, no changed production data. If incompatible, report exact boundary; do not redefine cohort/expected values.

## T3. Execute all applicable matched arms and diagnostic rendering

```bash
cd "$TARGET_WORKTREE"
"$PY" .handoff/issue-116/phase-a.py execute --head "$STAGED_SHA" --job "$JOBROOT" --media "$MEDIA" --resources "$MODEL_RESOURCES" --root "$CAMPAIGN" --freeze-sha "$FREEZE_SHA"
```
Retain actual exit immediately in execution-receipt.txt, full host-private stderr/stdout, phase terminal file. Producer uses exact parent decode selected stream and original audio SHA, existing runtime pcm_slice, whisper_challenger worker/identity/receipt on same PCM, supplementary MOSS lifecycle and actual bytes check, projected accepted and rejected observations. Same-model crop is NOT independent. T/A/AV use existing managed owned NInfer Messages with explicit schema, no verified-native-error recovery or length retry; native wire receipts checked for exact request SHA and one physical attempt. AV is one existing ReviewEvidenceProvider observation per fixed applicable case, with observed receipt and owner, frames, writing/scene evidence; no reference caption stream or answer exposure. Do not force treatment when unavailable. If a provider/attempt fails, stop native line on unknown state; preserve all settled prior arms and report unset arms; no replay after execution-intent.json exists, even if process exited before final report. Continue non-mutating preservation and pack/assessment of retained candidates. Repair ordinary failures before any dispatch or offline projection only, not by re-running settled inference. If actual API mismatch requires semantic decision escalate. Source comparison, generated complete owner allocation and isolated private SRT/ASS preview are diagnostic, not actual production selection or physical reconciliation. The renderer uses existing same owner geometry, not re-render of the production job. No claim of production eligibility, broad performance or physical acceptance. A single conjunctive model call proposes reading plus English; no separate new model adaptation or selection system.

Done: all admissible cases carry settled T/A/AV allocations or explicit unavailable/invalid/unknown disposition, raw acoustic and visual acquisition/exposure and original request/response receipts, actual diagnostic previews and costs. Do not claim pass solely from a terminal execution state.

## T4. Source-first assessment and bounded decision

```bash
"$PY" .handoff/issue-116/phase-a-review.py blind --root "$CAMPAIGN"
```
Inspect blind-options.json against the sealed source-first keys, not blind-key.json, actual request/rationale or arm labels. Existing exposed B may be recognizable; state that limitation. Compare actual English complete allocations, then diagnostic preview and B actual SRT/ASS separately for material meaning/readability. Do not use candidate model as grader; no model self-grade. For every option, create blind-grades.json as {case: {label: {meaning: 0|1|2|null, exact_lexical: "supported"|"unsupported"|"unresolved"|"not_applicable", consequential_harm: "yes"|"no"|"unknown", reason: string}}}. Meaning 2 = materially adequate, 1 = useful but materially incomplete/defective (state exactly what), 0 = material contradiction or substantially unusable, null = insufficient source/answer evidence. Assess introduced consequential harm relative to authenticated incumbent independently of gain; source-grounded polarity/speech act/participant/entity specificity etc; mark unknown if unresolved. Grade exact lexical claims only when independently corroborated, not on agreement with correlated editorial subtitles. Seal grades before revealing key. Capture finer within-grade material improvement/loss as reason with proposition-level comparison; conservative automated ordinal summary cannot itself pass a mechanism; Central adjudicates actual pairwise meaningful gains. Do not alter frozen grades after seeing treatment; contested cases require explicit separate adjudication.

```bash
sha256sum "$CAMPAIGN/blind-grades.json"
"$PY" .handoff/issue-116/phase-a-review.py summarize --root "$CAMPAIGN"
```
Report paired A vs T, AV vs A (applicable subset), T vs B, A/AV vs B, per-case evidence/lexical truth separately from materially improved English. Strict diagnostic A gate >=2 distinct source-supported material improvements vs T in A; AV >=2 over A in applicable subset, no new consequential harm on protected controls or actual integrity failure; distinguish joint acoustic channel from independent recognizer alone. If neither meets gate, return negative/inconclusive, preserve results, no alternate cohort or prompt tuning. If evidence supports meaning only, do not recommend canonical lexical correction. Closest failed boundary: nomination (not tested), availability, admissible acquisition, actual exposure, lexical discrimination, realization, structural validation, semantic selection (not tested) or delivery preview. Record competing explanations, source evidence strength, rare-term ambiguity, budget and visual applicability. Do not implement Phase B; Central decision required. Partial unsafe or unassessable results preserve explicit unknown, not fabricated score.

## T5. Preserve, deliver and stop

Capture unchanged job/export/media/owner checkout with before and after identical inventory semantics (all original job files, exact existing export scope, source bytes digest, owner ref/tree/status). Check no model/service lifecycle change beyond owned scoped sessions; capture actual before/after capacity/owned service status via native runtime and bounded process/listener proof, record host cost and per-arm known/unknown calls/usage/time/peak. Record actual service release, not just absence of GPU memory. Retain host-preservation.json and host-cost.json; test-receipt.txt, execution-receipt.txt, friction.yaml in campaign; source-first/grade/manifest commitments. On abort preserve original artifacts, no fake final receipt.

Evidence matrix (R required; S supporting):
| Criterion | Required artifact | Producer/observation | Identity/comparison | Privacy |
|---|---|---|---|---|
| T1 source/admission (R) | exact ref/tree/import/test receipt, historical packet digests, freeze | git + staged prepare; actual exits | kickoff head, accepted historical parent, actual model identity | public aggregate/private original |
| T2 freeze/source truth (R) | freeze.json, source-first.json, original case observations/extraction receipts, B actual allocation/delivered event binding, pre-inventories | prepare + native read_file and prior seal; SHA before dispatch | 13 fixed complete owners; stream, PCM, baseline data, source-only propositions | private |
| T3 causal channel (R) | acoustic.json, raw independent.json and MOSS receipts retained, visual.json, per-arm requests, response projection, native wire-proof, allocations/terminal and previews | phase-a execute actual exit + native journal/receipt | same exact owner/context, parent PCM, resource, request SHA, only declared channel differs | private |
| T4 grade (R) | blind-options/key/grades + summary and any ambiguity adjudication | review blind/summarize; direct source-first grading | same sealed cohort, compare T/A/AV/B with exact response and actual selected English | private |
| T5 preservation/cost (R) | job before/after, host-preservation/cost, exits, friction | native inventory, resource lifecycle/telemetry and actual command proof | pre→post job/export/media/owner; settled/unknown physical requests | public aggregates/private original |
| S | host-native diagnostic stills/crops/model checkpoint/raw logs | actual files with verified digest | host-private originals only | never Git or chat attachment raw media |

Private original raw independent and MOSS observations, original requests/native logs incl visual wire receipts and original B exact deliveries stay host-private. Include in the shareable packet minimal exact source-bound projected receipts needed for independent adjudication; e.g. acoustic.json contains the projected accepted/rejected hypotheses, raw worker key/digest/device, MOSS generation provenance and crop digest separately, original native text response content and diagnostics retained (raw reasoning excluded). Append additional bounded JSON part(s) before manifest seal if the automatic packet does not contain required B source delivery and raw observation identity proofs or original extraction receipts. Preserve originals and state every missing artifact, do not repeat model inference for evidence projection. All Central-readable filenames <=140000 bytes, UTF-8, mode 0600, outside Git. Verify inventory equality, lengths, hashes and reconstruct fragment order via offset_chars and projected_utf8_sha256. Screen every member for secret/private credential fields, raw model reasoning, image/audio bytes, unneeded absolute paths; if unsafe redact with explicit original SHA/projection limitation; keep original host-local. No binary zip/tar attachment. Generate directly:
```bash
"$PY" .handoff/issue-116/phase-a-review.py pack --root "$CAMPAIGN" --out "$SCRATCH_ROOT/central-readable"
```
Pack requires freeze; if preparation blocked, directly generate minimal private UTF-8 blocker receipts and manifest without fabricating evidence. Verify every included part after any supplementary projection, final manifest SHA and count. Attach all files in actual central-readable directory in next Central message.

Public-safe branch evidence only: .handoff/issue-116/evidence/slice-1/summary.json and manifest.json (aggregate case/arm counts, gate signals, all test/exit/source head/runtime *public-safe digests*, private manifest hash, evidence omissions, scoped preservation and cost aggregates, no case text, private IDs or paths). Do not include grading keys, raw model reasoning, source text, filenames containing private titles, private command arguments, private paths, token IDs, logs, credentials or reversible payloads. Include safe friction summary separately or in manifest; full friction private. Before any correction/evidence commit inspect exact diff and check remote head:
```bash
git -C "$TARGET_WORKTREE" diff --check
git -C "$TARGET_WORKTREE" ls-remote --heads origin refs/heads/issue/116
git -C "$TARGET_WORKTREE" rev-parse HEAD
# Only if exact current remote == exact local parent: add explicit approved paths and commit.
git -C "$TARGET_WORKTREE" add .handoff/issue-116/evidence/slice-1/summary.json .handoff/issue-116/evidence/slice-1/manifest.json
git -C "$TARGET_WORKTREE" diff --cached --stat
git -C "$TARGET_WORKTREE" diff --cached --check
git -C "$TARGET_WORKTREE" commit -m "Record issue 116 phase A diagnostic evidence"
git -C "$TARGET_WORKTREE" push origin HEAD:refs/heads/issue/116
git -C "$TARGET_WORKTREE" ls-remote --heads origin refs/heads/issue/116
```
Never force/rebase/retry ambiguous pushes; read exact remote first. If mechanical fixes necessary, one consolidated separate source commit for .handoff/issue-116/phase-a.py, .handoff/issue-116/phase-a-review.py, tests/test_issue116_phase_a.py only, same parent proof/ref readback, rerun invalidated checks and bind new source SHA. If remote moved STOP STALE. Evidence carrier SHA != tested source SHA, verify child diff evidence-only. Leave accepted checkout, model config, outputs and worktree intact. Return exact refs/head/tree, tested vs evidence carrier, per-T PASS/FAIL/BLOCKED and phase terminal COMPLETE/PARTIAL/BLOCKED/STALE, mechanism gate disposition (not production acceptance), deviations diff and reasons, remaining boundary, EVIDENCE_PACKET_REQUIRED, GITHUB_EVIDENCE_ROOT, GITHUB_EVIDENCE_COMMIT, TESTED_SOURCE_SHA, EVIDENCE_REQUIRED_ARTIFACTS, EVIDENCE_INCLUDED_ARTIFACTS, EVIDENCE_MISSING_ARTIFACTS (items/reasons), EVIDENCE_PRIVACY_CHECK, EVIDENCE_INTEGRITY_CHECK, EVIDENCE_ARCHIVE_REQUIRED=no, PRIVATE_ARCHIVE_ADDS_REQUIRED_EVIDENCE=yes, PRIVATE_ARCHIVE_UPLOAD_REQUIRED=no, CENTRAL_REVIEW_ATTACHMENT_REQUIRED=yes, verified private directory/files/count and manifest SHA256. Finish with REQUIRED OPERATOR ACTION: Attach every verified plain-text file in <actual central-readable directory> to the next Central message. No extra PR or deploy.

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
Return full canonical form, including successful corrections/annotations and COMMANDS_MATCH_HANDOFF. Never reset friction because eventual execution passed. End at Phase A decision boundary.

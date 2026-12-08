# Issue #70 — Slice 1: frozen delivery and Studio evidence admission
Central-authored execution contract; no production changes in this slice. Parent #64; #65, #67, #68, #69 closed. Main/control 054831f4610cd2080c4039530d3658fab74537a9, tree a6b3167d1a005e085f8a464b84a7d0c89a733604. The kickoff supplies the immutable staging commit/tree/blob; this file cannot self-reference its own commit. Read this entire file at that commit before executing. Scope #70 A host-dependent evidence; Central retains complete source/consumer audit and all B implementation and tests. No design decisions delegated. One branch, no PR in this phase.

## Authority and intent
Harness: Codex CLI, build-equivalent bounded host execution intent (not an OpenCode native role). Launch directory /workspace/nvidia-transcribe. Use ordinary authenticated launcher and permissions; do not bypass sandbox or invoke another harness to bypass denial. The operator providing the kickoff explicitly authorizes this contract. No additional confirmation for routine preparation or execution. 
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed (scratch/command repair only; no tracked source changes)
SOURCE_REMOTE_UPDATE=forbidden
REMOTE_UPDATE=forbidden (source)
EVIDENCE_REMOTE_UPDATE=allowed (one sanitized evidence-only commit to issue/70)
EVIDENCE_ROOT=.handoff/issue-70/evidence/slice-1
EVIDENCE_PACKET_REQUIRED=yes
LOCAL_SUBSYSTEM_REMEDIATION=forbidden
INDEPENDENT_PR_REVIEW=forbidden
Mutable surfaces: fresh private scratch, isolated Git worktree creation and its generated ignored/private outputs, one sanitized evidence-only commit; no production source/config/service/model/data mutation. No retention activation, deletion, overwrite, job submit/cancel, model downloads, ASR/MT/review/vision requests, external LLM assessment, deployment, PR, merge, close, force push, rebase, resetting owner checkout. Never stop or restart existing services; no competing GPU workload. Preserve all old outputs and negative receipts. Repair routine execution problems in same campaign; no semantic source changes or changed expected results. Escalate semantic design, uncertain behavior, source/authority conflicts, unexpected branch movement, private/secret exposure, irreversible operations, or out-of-scope mutations. Continue independent safe work. No duplicate Actions runs or full suite (main Verify 47988752392 passed at exact control; no candidate production code). 
   
## Central source audit and decision boundary
Current native Studio API already has job/history, logs, preview, artifacts, exports, media roots, guard and single-worker queue. Current frontend has typed options and semantic JSON, and SRT/ASS preview; API source type includes path/upload/url/contract, task types transcription/translation/subtitles; no dedicated selected-English rerender task or review-projection route in inspected route inventory. Existing CLI generate-subtitles --re-render is inference-free, requires translated.contract.json in output dir; do not invent a parallel renderer. render_receipt.py resolves current format basenames and failed-review salvage, scripts/semantic_evidence.py render_inventory reconciles physical event ownership/text/timing/style and actual/native effective intervals, scripts/evaluate_display_schedule.py renders twice from immutable contract/config/observations without media or models. Reuse these, not speculative UI schemas or raw checkpoint endpoints. Current native chronology/strict selection and NInfer resource policy unchanged. Full consumer-level source audit and security/lifecycle design remain Central work; no local redesign, no acceptance of current security beyond its actual supported boundary. In particular, metadata alone does not establish physical geometry or historical producer provenance, and existing output manifest is not a general selected-English admission contract.

## T1 — Admit exact source and private scratch
From /workspace/nvidia-transcribe, separately execute:
```bash
git remote get-url origin
git status --short
git rev-parse HEAD
git ls-remote origin refs/heads/main refs/heads/issue/70
git fetch origin refs/heads/issue/70
git rev-parse FETCH_HEAD
```
Require main/control and branch equal kickoff identities, origin fvanevski/nemovox (do not print credentials), FETCH_HEAD equals staging commit before object proof. Record owner state, do not require owner clean or switch it. Set TARGET to kickoff full SHA, then:
```bash
git cat-file -t "$TARGET"
git rev-parse "$TARGET^{tree}"
git rev-parse "$TARGET:.handoff/issue-70/slice-1.md"
git diff --name-status 054831f4610cd2080c4039530d3658fab74537a9 "$TARGET"
```
Require commit/tree/blob match kickoff and only this instruction file differs from main. Use a private collision-safe scratch root outside Git; select a fresh root on collision, never clean an existing root.
```bash
umask 077
OWNER=/workspace/nvidia-transcribe
SCRATCH=$(mktemp -d /tmp/nemovox-70-s1.XXXXXXXX)
mkdir "$SCRATCH/evidence" "$SCRATCH/raw" "$SCRATCH/reports" "$SCRATCH/frames"
git worktree add --detach "$SCRATCH/candidate" "$TARGET"
```
Record actual absolute paths; use explicit workdir in later calls. In candidate root run separately:
```bash
git rev-parse HEAD
git status --short
```
Use owner interpreter /workspace/nvidia-transcribe/.venv/bin/python (verify actual executable, Python and imports; if absent report BLOCKED, no replacement environment). Rebind explicit variables after any environment source, never print env or source live model credentials. No env file needed for CPU diagnostics. Each shell invocation must use concrete actual scratch path and workdir or re-source a private campaign variable file containing only admitted paths. From candidate:
```bash
env -u NEMOVOX_MODEL_RESOURCES -u NEMOVOX_LIFECYCLE_CONFIG PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 /workspace/nvidia-transcribe/.venv/bin/python -c 'from pathlib import Path; from nvidia_transcribe import subtitles; from scripts import semantic_evidence; root=Path.cwd(); assert Path(subtitles.__file__).resolve()==root/"src/nvidia_transcribe/subtitles.py"; assert Path(semantic_evidence.__file__).resolve()==root/"scripts/semantic_evidence.py"; print("candidate imports PASS")'
ffmpeg -version
fc-match 'DejaVu Sans'
nvidia-smi
```
Record FFmpeg/libass availability, font path/version and GPU snapshot without unrelated process details. No GPU use. Done: identity receipts, clean candidate and private scratch, actual runtime or typed blocker.

## T2 — Recover frozen evidence without regeneration
Use accepted historical receipts first, then bounded owner output/job/qualification roots (no whole HOME/weights or unrelated repo search; /workspace/pyannote read-only). Reuse:
- #65 final acceptance https://github.com/fvanevski/nemovox/issues/65#issuecomment-7496247338 and diagnostic https://github.com/fvanevski/nemovox/issues/65#issuecomment-7494196313; docs/ISSUE_65_QUALIFICATION_HANDOFF.md has original discovery instructions. FR 12 occurrences and JA 68 original occurrences are historical anchors; exact private manifests, not these counts, identify actual specimens.
- #67 delivery https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523072990 and final lineage https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523222263: accepted archive SHA256 dcd66a0c9462fe96f4c3a2542bf371859d5ab8d7af0ac391b91c0d1010275f9e, 11470 bytes; two FR delivery witnesses, original historical producer 01cbeb03913cb7de3687da97208e5bfe15f0ce20 and current main. Current ordinary public job has 12 occurrences and 14 events per format. Prefer current ordinary FR; historical recovery may be used only as diagnostic not novel control.
- #69 final transfer https://github.com/fvanevski/nemovox/issues/64#issuecomment-7531057977: fixed FR/JA/ZH research cases; no physical render asserted. Use ZH only if actual compatible selected-English contract and render inputs available. #69 nonpromotion unchanged.
Freeze one original #65 FR, one original #65 JA, one current #67 FR, one compatible ZH if available, and at most one separately retained recording adding a missing dense/overlap/short/long control. If duplicate exact contract hashes, deduplicate and record exposure. Select by provenance and coverage before inspecting performance; no favorable reruns. Missing or incompatible material stays missing; not a negative. Inventory candidate exclusions, distinguish previously exposed vs novel independent (unknown is not independent). For each admitted alias: original producer SHA/run ID, source/media digest if attested, selected-English contract, render metadata, current manifest-selected physical SRT/ASS, presentation.observations.json, effective SubtitleConfig from original recorded settings/CLI/job receipt (not guessed from filename or defaults), render stem, format membership, native review checkpoint where retained and compatible, source/primary/proposal/selected/atomic coverage, original hash/size and missing reason. Preserve input hashes, source contract and original files read-only. No raw logs/checkpoints/token arrays in transferred packet. For untrusted archive list members first; reject traversal, duplicate members, links and special files; read explicit members only into new owner-only scratch. Do not blindly extract archives.
For normal retained directories use repository manifest resolver, never dereference metadata absolute file paths or use stale glob fallback to claim current lineage. For every exact file compute sha256sum and byte size; source/read provenance separately. If config unavailable, mark exact original replay unavailable; may run a clearly separate current-default diagnostic using dataclasses.asdict(SubtitleConfig()) only, not pretend historical settings.
Done: frozen cohort manifest with source/producer identity, complete availability and explicit gaps. No new model inference to fill missing evidence.

## T3 — Physical lineage and current CPU renderer characterization
All calls from candidate root with authenticated owner Python, no live configuration, private outputs. For each admitted case bind CASE_DIR to actual frozen copy directory containing translated.contract.json, subtitles.metadata.json and manifest-selected outputs. Run this literal read-only validation against copy (CASE_DIR passed as argv, not interpolated into heredoc). Save stdout/stderr/exit under raw; no raw error text published:
```bash
env -u NEMOVOX_MODEL_RESOURCES -u NEMOVOX_LIFECYCLE_CONFIG PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 /workspace/nvidia-transcribe/.venv/bin/python - "$CASE_DIR" <<'PY'
import hashlib,json,sys
from pathlib import Path
from nvidia_transcribe.render_receipt import rendered_artifact_paths
from scripts.semantic_evidence import render_inventory
p=Path(sys.argv[1]).resolve(strict=True)
c=p/"translated.contract.json"
m=p/"subtitles.metadata.json"
assert c.is_file() and not c.is_symlink() and m.is_file() and not m.is_symlink()
raw=c.read_bytes()
meta=json.loads(m.read_bytes())
files={k:v.read_bytes() for k,v in rendered_artifact_paths(p,meta).items() if k in ("srt","ass")}
r=render_inventory(json.loads(raw),meta,files,contract_sha256=hashlib.sha256(raw).hexdigest())
print(json.dumps({"state":r["state"],"scope":r.get("scope"),"formats":{k:{x:v[x] for x in ("state","event_count","dispositions","sha256") if x in v} for k,v in r.get("formats",{}).items()}},indent=2))
PY
```
Physical absence is not reconciliation PASS; record actual state for each format. If validator rejects, preserve exact error privately; no data repair, fallback validator, or guessed ownership. Historical schema incompatibility explicitly classified. If compatible native checkpoint exists, reuse original accepted #65/#67 projections at actual identity, not repeat whole exporter; for an otherwise missing representative case use existing public export-foundation only on hash-bound current-compatible inputs per docs/SEMANTIC_EVIDENCE_FOUNDATION.md, private output and verify-foundation. No guessed comparator verdict or source truth. Return bounded structured rows with complete atomic allocations for Central API design, independent of raw checkpoint: source/primary/proposal/selected availability, actual finding and owner IDs, veto/deferral/uncertainty and absent vs incompatible state; dialogue only in screened private packet where necessary. Do not expose raw reasoning or unbounded request payload.
For each admitted compatible selected contract with frozen config (and retained observations if present), bind CONTRACT, CONFIG, OBS, STEM, REPORT to absolute frozen paths, stem and fresh output leaf. Both formats required for evaluator (historically unrequested format is a new diagnostic render only). Do not create REPORT leaf; script owns it. Use current renderer exactly:
```bash
test ! -e "$REPORT" && test ! -L "$REPORT"
env -u NEMOVOX_MODEL_RESOURCES -u NEMOVOX_LIFECYCLE_CONFIG PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 /workspace/nvidia-transcribe/.venv/bin/python scripts/evaluate_display_schedule.py --repo "$PWD" --contract "$CONTRACT" --config "$CONFIG" --observations "$OBS" --episode-stem "$STEM" --output "$REPORT"
```
Omit --observations pair only if unavailable; label no-observation fallback separately. Each fresh leaf, no overwrite. Preserve original and generated hash, evaluator exit, metrics.json and private-lineage.json. Compare actual original formats only when matching producer/config/font/observations can be authenticated; otherwise historical-to-current differences diagnostic not regressions. Original physical lineage verification independent of reproducible current renderer. Recheck all frozen inputs. No alternative scheduling treatment in this first campaign (Central will choose justified treatment from observed failures; no ablation or reruns for favorable result). 
Prospective hard invariants for later paired treatment: preserve all admitted non-suppressed selected tokens and complete atomic allocation, exact source/speaker/native/effective intervals, account all occurrences and overflow/unrenderable explicitly, no added missing/suppressed display, invalid durations, unintended reordering, contradictory overlaps or worsened actual clipping/occlusion; both SRT and ASS usable, no changes to model receipts. Baseline metrics: counts, occurrence coverage/dispositions, >20/22/25 CPS, <1/<1.2s dwell, median/max CPS, peak simultaneous chars/events, pressure seconds, onset shifts, style overlap (not equivalent to physical overlap). Qualitative readability and actual measured clipping/overlap separate from CPS. Future candidate must repair observed target failure, not merely improve averages at cost of selected text/speaker integrity; Central freezes paired material thresholds, controls, and acceptable tradeoffs after baseline before any candidate sweep. Baseline is diagnostic, no quality superiority or novel independent label claim. 
Done: all admitted cases have physical reconciliation or typed gap, repeat renderer hashes/lineage, metrics and frozen input proof. No model requests: run only the inspected renderer/evidence paths, record commands/import identity and no owned unit start/request changes observed; no CLI job generation.

## T4 — Actual presentation and ordinary Studio baseline
For up to six preselected frames across cohort, choose first dense overlap, first >22 CPS, first <1s dwell, first single ordinary cue and first multi-line/long cue where available; deduplicate; select by chronological position not visual outcome. Include one source caption or safe-area case if admitted retained observations indicate it. Use actual current emitted ASS, matched known font/libass, admitted video stream from same recording with hash/identity; do not open external subtitle streams. If video unavailable, synthetic black frame only as controlled rendering witness; not actual picture placement. For real frame use selected actual video index (v: ordinal, non-attached) from ffprobe. Bind MEDIA, VIDEO_ORDINAL, T, FRAME_DIR to actual values, use new private per-frame dir, copy exact admitted ASS as baseline.ass. From FRAME_DIR:
```bash
ffmpeg -hide_banner -nostdin -ss "$T" -i "$MEDIA" -map "0:v:$VIDEO_ORDINAL" -an -sn -dn -vf showinfo -frames:v 1 frame.png
ffmpeg -hide_banner -nostdin -i frame.png -vf "setpts=PTS+$T/TB,ass=baseline.ass" -frames:v 1 baseline.png
```
Confirm actual decoded frame/seek and playback timing; record source duration/time and font, viewport, actual visible lines, cropping, on-picture/caption collision, distinguish overlapping speakers and any clipping. Record bounded actual images or crops privately, no full media; if exact presentation timing not established label uncertain. Synthetic controls may use ffmpeg lavfi color with same play resolution and exact ASS/time, label synthetic. Do not perform broad font/install/player campaign.
Read-only existing Studio: determine actual owner unit/listener via existing records/readback, no restart, no arbitrary port guesses. Verify loopback and source/asset identity, job inventory before/after (IDs/digests/counts only in public), existing supported read-only preview/artifact retrieval on an admitted retained job, actual browser playback if already available (JASSUB vs SRT fallback; record viewport and cue/time/format, actual observed geometry/visibility; HTTP/HTML alone not browser playback). For actual discovered BASE loopback URL and admitted JOB_ID:
```bash
curl --fail --silent --show-error "$BASE/api/health"
curl --fail --silent --show-error "$BASE/api/job-history?offset=0&limit=1"
curl --fail --silent --show-error "$BASE/api/jobs/$JOB_ID/preview"
curl --fail --silent --show-error "$BASE/api/jobs/$JOB_ID/artifacts"
```
Redirect each output to new private scratch files; do not expose job paths/text. No upload, job mutation, new live service, external URL, or new dependencies. Inspect native browser route only if already available; report BLOCKED if unavailable (later candidate actual browser smoke remains mandatory if affected). Compare served asset identity and existing receipt, do not assert fresh deployment from this baseline. Preserve history/config/registry; inspect read-only non-secret hashes and service/process identity, before/after. Done: bounded real or explicitly unavailable layout and browser baseline, no live mutation; no model execution.
 
## T5 — Evidence matrix, privacy, publication, handback
Required matrix:
| Criterion | Artifact | Observation | Identity/comparison | Privacy |
|---|---|---|---|---|
| E1 exact source and no mutation | admission.json, source/input hashes, before/after | Git/native interpreter/runtime above | kickoff, exact main, owner state | sanitized |
| E2 frozen cohort/availability | cohort.json, private input manifest | original receipts and frozen hashes | producer vs current/exposure, language/density | sanitized counts/hashes; private originals host-only |
| E3 selected/physical/atomic | lineage summary, original validation and current evaluator receipts | render_inventory, evaluate_display_schedule | original vs current separate; each format, repeat digests | aggregate public; bounded selected rows/physical bytes private |
| E4 actual delivery geometry | frame and playback report | libass actual frame/crop, browser existing path | exact selected contract/format, time/font/viewport | aggregate public, images private |
| E5 preservation and no inference | preservation.json | frozen hashes, history/asset/config/runtime readback, zero acquisition/POST observed | before/after, exact source | sanitized |
| E6 packet integrity | manifest.json, archive hash, friction, remote readback | exact file inventory/sha256 | executed source vs evidence carrier | public sanitized, private archive |
Supporting: prior accepted #65/#67 source/CI/host proof, not rerun; optional ZH/novel unavailable reason. Every criterion PASS/FAIL/BLOCKED, partial evidence retained. E4 missing video/browser is an explicit gap, not physical PASS; no independent quality qualification in this slice. 
Private archive only for necessary bounded evidence not publishable: screened per-case exact selected/physical rows and representative actual images if needed, original hashes and sanitized commands/logs; raw original checkpoints, raw native provider requests/reasoning, reversible token arrays, credentials, env dumps, full media, weights, unrelated paths, full job logs stay host-private. Distinguish redacted projections from originals by separate digests. Build one new private delivery dir under scratch; explicit allowlist manifest relative path, bytes and SHA256, verify no symlink/special/traversal/duplicates, verify archive membership/size/digest after tar creation. Provide path, size, full digest, actual member count, omitted material and why; operator attaches privately to Central. No full private archive on GitHub. Use existing receipts where already authenticated. 
Public evidence branch: write only sanitized aggregate JSON/Markdown and friction into .handoff/issue-70/evidence/slice-1, no raw dialogue or reasoning, media or paths, even if repo private. Include explicit file SHA256/size manifest and private archive hash/size, not private path. Screen every file for credentials and reversible content before commit. From isolated candidate (currently detached), add only named evidence directory, inspect complete staged diff; verify no production/build/config/test inputs changed. 
```bash
git diff --cached --check
git diff --cached --name-status
git ls-remote origin refs/heads/issue/70
```
Require expected starting branch SHA before commit/push. One evidence-only commit parent exactly kickoff SHA, no source commits. Record new commit/tree and parent; push ordinary non-force HEAD:refs/heads/issue/70 only if remote unchanged, no PR. Read back authoritative remote branch and compare actual new SHA. On ambiguous write, read state before any retry; on unexpected head movement or non-fast-forward STALE, preserve packet locally, no rebase/force. Keep original execution SHA in receipts; evidence carrier distinct. No full suite rerun for documentation/evidence-only; Central authenticates tree/input equivalence. Retain scratch and worktree, no cleanup required. 
Handback in conversation: FINAL=PASS_EVIDENCE|PARTIAL|FAIL|BLOCKED|STALE; exact repo/branch/main/staging/observed candidate tree and instruction blob; actual harness/version/role and launch path, source identity, E1–E6 per criterion with observations and evidence locations, cohort counts/availability and exclusions, display metrics/gaps, native and physical receipt mapping, source/host preservation, all deviations with diffs/reasons, source mutation no, evidence commit parent/new/tree/readback and paths; private archive actual path/bytes/SHA256/manifest, delivery state and residuals. No merge recommendation or claim issue implemented. 
STOP: after all admissible frozen-cohort/baseline evidence and delivery, or typed blocker (continue independent safe work). Stop branch-bound work on STALE; no unauthorized actions. Central consumes the evidence, finishes consumer audit, designs consolidated implementation and prospective display intervention only if justified.

Canonical GHDEV-10 friction template (copy all fields per event, preserve correction and guard annotations):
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
For nonempty ledger also return COMMANDS_MATCH_HANDOFF yes/no. Use native Git and Python first; Serena for specific semantic links only, GitNexus for distinct architectural dependencies if fresh, Probe for a remaining retrieval gap, RTK only if it preserves required raw evidence and actual harness supports it. Do not repeat tool discovery or bypass guard; record real friction separately. 

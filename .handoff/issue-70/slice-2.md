# Issue 70 / slice 2 — integrated qualification

## Authority and stop conditions
Central authored the production implementation, regression tests and this qualification. Execute against the immutable commit/tree and instruction blob in the kickoff. Accepted prior evidence carrier: 265e2135a7f8eed376aa85b713994b18725ade46. Main control: 054831f4610cd2080c4039530d3658fab74537a9. Issue 70 / roadmap 64. No promotion, merge, closure, external data deletion, model inference or production-service changes. This contract is operator authorization for the declared scope; no repeated approval. Antigravity CLI build-equivalent host execution, continuing the actual slice 1 harness. If a different harness is used, preserve all accepted slice 1 evidence/identity, remaining browser boundary and existing scratch, use native Bash shapes below, report transition and actual permission/command friction.
SEMANTIC_REMEDIATION=forbidden
MECHANICAL_REMEDIATION=allowed
SOURCE_REMOTE_UPDATE=allowed (only deterministic static or unambiguous in-scope integration repair, one consolidated commit)
EVIDENCE_REMOTE_UPDATE=allowed (one evidence-only commit)
EVIDENCE_ROOT=.handoff/issue-70/evidence/slice-2
EVIDENCE_PACKET_REQUIRED=yes
LOCAL_SUBSYSTEM_REMEDIATION=forbidden
INDEPENDENT_PR_REVIEW=forbidden

All actual test expectations, behavior, public schemas, evidence validators and security gates are protected. Central adjudicates source/semantic defects; return exact reproducer and complete failure evidence, not a new implementation. No PR by agent. No changes to workflow/validation authority, dependencies, production configuration, systemd or model services. Continue independent safe work on a typed blocker. Unexpected remote head movement = STALE; no rebase, force push, destructive checkout or overwrite.

## T1 — exact source and isolated environment
From /workspace/nvidia-transcribe (owner), verify origin and current status without changing owner. Use native commands:
```bash
git fetch origin refs/heads/issue/70
git rev-parse FETCH_HEAD
git show --no-patch --format='%H %T %P' FETCH_HEAD
git rev-parse FETCH_HEAD:.handoff/issue-70/slice-2.md
```
Compare to kickoff before proceeding. Retain slice 1 scratch /tmp/nemovox-70-s1.VeTAdAWY. Create fresh private scratch with umask 077 and mktemp -d /tmp/nemovox-70-s2.XXXXXXXX; set RUN to that path. Set OWNER=/workspace/nvidia-transcribe, CANDIDATE=$RUN/candidate, TARGET to verified full commit, PY=$OWNER/.venv/bin/python, STUDIO_PY=$OWNER/.venv-studio/bin/python. From owner:
```bash
git worktree add --detach "$CANDIDATE" "$TARGET"
mkdir -p "$RUN"/{jobs,uploads,exports,raw,portable,home}
printf '%s\n' '{"version":1,"services":{}}' > "$RUN/lifecycle.json"
cd "$CANDIDATE"
git status --porcelain
git rev-parse HEAD HEAD^{tree}
git diff --check 265e2135a7f8eed376aa85b713994b18725ade46 HEAD
PYTHONPATH=src:. "$PY" -c 'import nvidia_transcribe, nvidia_transcribe.subtitles as s; print(nvidia_transcribe.__file__, s.__file__)'
PYTHONPATH=src:. "$STUDIO_PY" -c 'import nvidia_transcribe, fastapi, uvicorn; print(nvidia_transcribe.__file__, fastapi.__version__, uvicorn.__version__)'
```
Verify both imports resolve to candidate, not editable owner installation. Record actual interpreter and FFmpeg/libass/font identity; no GPU use. Record production service PID/status, historical job count and ID digest, owner HEAD/status, index HTML digest, registry digest (never contents), owned model-service state before/after as in slice 1. Use existing trusted Actions for deterministic full Verify (Central owns dispatch/readback); do not repeat full suite. Targeted host-only repro on a failure is allowed. Build actual candidate assets: from "$CANDIDATE/web", npm ci then npm run build using existing locked dependencies (no dependency changes). Capture exact asset manifest hashes and build result. If dependency access fails, do not bypass lock; report blocker and continue CPU work.

## T2 — reuse cohort, stage private carriers, no inference
Reuse authenticated slice 1 public cohort .handoff/issue-70/evidence/slice-1/cohort.json and private input manifest. Archive SHA256 14b58248272aa93ace9c12ad5ed4b8cdf62e7b6c05ebd7d8b34030651d3fd6f3 (11098073 bytes). Original five aliases fr-65, ja-65, fr-67, zh-65, zh-long-retained. Use retained exact paths under prior scratch and admitted owner paths (bounded find of translated.contract.json, subtitles.metadata.json, metrics.json and private input manifest if needed); match full digests in cohort, never infer by basename alone. Reuse exact original media paths/hash receipts, verify file identity before use; don't regenerate. If absent, explicit missing. Make independent regular copies (not hardlinks/symlinks) for the two isolated job carriers below. Original actual artifacts/metadata/checkpoints stay private, no raw checkpoint HTTP retrieval. For each alias, set SRC to verified directory with translated.contract.json and subtitles.metadata.json, MEDIA to actual verified source media path, ALIAS to fr-67 or ja-65. JID=11111111111111111111111111111111 for fr-67; JID=22222222222222222222222222222222 for ja-65. JA historical Studio job 5cda134d64fa4552b849b0c4d0a85601 (do not touch it). Execute from candidate:
```bash
PYTHONPATH=src:. "$STUDIO_PY" .handoff/issue-70/seed-slice2-carrier.py "$RUN/jobs" "$SRC" "$MEDIA" "$ALIAS" "$JID"
```
The carrier is deliberately synthetic job metadata around original immutable artifacts, not a claim of an original Studio execution. No fabrication of semantic or physical evidence. Keep source path and media filename private. Record carrier creation and source digest matches.

## T3 — integrated Studio API and browser qualification
Use isolated runtime only. Set explicit media roots to colon-separated verified MEDIA parent directories for the two carriers. Set NEMOVOX_MEDIA_ROOTS accordingly. Confirm chosen loopback port 8766 unused (ss -ltn); if busy select another free loopback port and report, never stop another process. From candidate:
```bash
export NEMOVOX_STUDIO_JOBS="$RUN/jobs" NEMOVOX_STUDIO_UPLOADS="$RUN/uploads" NEMOVOX_EXPORT_ROOTS="$RUN/exports"
export NEMOVOX_MODEL_RESOURCES="$RUN/NO_MODEL_REGISTRY.json" NEMOVOX_LIFECYCLE_CONFIG="$RUN/lifecycle.json" NEMOVOX_LIFECYCLE_LOCK="$RUN/lifecycle.lock"
export NEMOVOX_CLI_PYTHON="$PY"
export NEMOVOX_STUDIO_UPLOAD_BUDGET=1048576
PYTHONPATH=src:. "$STUDIO_PY" -m uvicorn nvidia_transcribe.studio_api:app --host 127.0.0.1 --port 8766 --workers 1 >"$RUN/raw/studio.log" 2>&1 &
SERVER_PID=$!
```
Keep actual child identity; verify /api/health and / HTML hash equal candidate build, actual imported source, listener, no production service mutation. Missing model registry deliberately fails closed; no real model configs or credentials. Use BASE=http://127.0.0.1:8766 (or actual reserved port). Use curl --fail-with-body --silent --show-error, JSON to private files; bounded poll with timeout 120s. Verify FR current review pages limit=1 and later receipt from first response. Canonical replay from the same frozen v6 checkpoint must agree with full page union (decision owners, allocations, selected text and findings, decision counts >0; no raw checkpoint/context/token arrays). Compare expected from candidate review_projection.replay_comparisons on original files (no model). JA returns explicit incompatible, not zero decisions. Missing checkpoint and tampered checkpoint tested with separately copied synthetic carrier, never original; no destructive edit of original. Test stale receipt 409, missing receipt on offset 409, malformed bounds 422, unknown job 404, raw checkpoint artifact download 404, symlink/path escapes, foreign Origin/Host and absent mutation header rejected. Use only isolated fixture mutations. Test non-presentation options rejection 422 and stale contract digest 409. Record actual HTTP status and privacy-safe fields (not full response dialogue).
POST one FR rerender using exact contract sha from cohort with header X-Nemovox-Request: 1, content-type application/json and body:
{"contract_sha256":"4ca002071914195c612d49953d2c24385b180749d4a1bde4add7521ebad7711c","options":{"target_cps":16,"min_display":1.4,"formats":["srt","ass"]},"export":{"destination":"<actual RUN/exports>","artifacts":["srt","ass"],"save_remote_media":false}}
Construct JSON with Python/json.dumps or jq -n --arg for actual path, no literal placeholder sent. Poll /api/jobs/ID until complete/failed/cancelled; check receipt and hashes for both delivered files, source contract equality, explicit export copies, canonical physical validation, parent artifact hashes unchanged, stage history and subprocess log show no ASR/MT/review. Child /review uses original bound checkpoint and selected English. POST stale or invalid contract/options cannot create a job. Check retention on parent/child and active/synthetic queued state; only generated subtitle inventory, automatic_deletion/deletion_authorized false, no deletion. Upload admission: small synthetic permitted-format file within 1 MiB, over-cap synthetic request rejected before storage; no original media upload. Verify cancel/rollback from Central regression evidence; if practical exercise isolated queued cancellation via actual API, do not race or rerun until lucky. Record terminal outcome (completion vs cancel race); deterministic regression covers the other path. No production endpoint mutations. 
Browser mandatory: real installed browser or existing automation, never HTTP/HTML alone. If CLI cannot drive browser, provide operator the live candidate URL and carrier IDs while this campaign is active; ask for actual manual browser actions only, not another agent campaign. From candidate UI select JA historical carrier, play/seek a known active subtitle interval, demonstrate actual JASSUB canvas or explicitly observed supported fallback and its subtitle text, timeline and controls; exercise SRT-only rerender (select only SRT) via UI and verify playback with actual SRT overlay, new job and unchanged parent. If existing browser DevTools supports blocking one ASS resource, optionally verify actual ASS-init failure fallback in the candidate browser session, not production. Also inspect FR review panel, navigate a receipt-bound next page, verify atomic allocation and explicit missing/incompatible state on JA. Record browser version, actual visible UI, playback time/seek, screenshots private, errors and media decode capability; if real video cannot play, distinguish codec issue from application defect. No new browser installation. Browser blocked if not observed; no waiver. Preserve before/after source/media hashes. Stop only the recorded candidate uvicorn PID after tests and operator browser actions; never kill production PID or stop an existing service. Confirm listener released.

## T4 — frozen controlled presentation experiment
Renderer source and defaults unchanged. Reuse slice 1 baseline metrics and exact original render/config/observations/stem digests; verify source renderer SHA256 dbc2500823453c19a2564f63bb8ca866df1870e9912a5e05062c55e066f09135. Freeze ONE opt-in combined treatment: target_cps=16.0 and min_display_s=1.4; all other inputs identical. This tests the combined control, not either parameter independently. For each of five cases use verified baseline config path CONFIG, contract CONTRACT, actual original stem STEM, observations OBS if present. Prepare fresh treatment config TC in RUN using:
```bash
"$PY" -c 'import json,sys; from pathlib import Path; d=json.loads(Path(sys.argv[1]).read_text()); d.update(target_cps=16.0,min_display_s=1.4); Path(sys.argv[2]).write_text(json.dumps(d,indent=2)+"\n")' "$CONFIG" "$TC"
PYTHONPATH=src:. "$PY" scripts/evaluate_display_schedule.py --repo "$CANDIDATE" --contract "$CONTRACT" --config "$TC" --observations "$OBS" --episode-stem "$STEM" --output "$NEWLEAF"
```
Omit --observations pair only for fr-67 (baseline no observations). NEWLEAF must not exist. Compare to authenticated baseline metrics; no baseline rerun needed if exact input hashes, renderer and runtime match. If runtime mismatch, classify, do paired baseline only for affected case. Preserve private raw output/lineage; use existing canonical physical validator with corresponding actual bytes and metadata where applicable. Check selected tokens, occurrence ownership, atomic membership, speaker/intervals, no new overflow/unrenderable, chronological positive durations, repeat reproducibility, all source digests unchanged. Prospective engineering benefit gate: for every case/format no increase in above_25_cps or under_1s counts, no increase in high_simultaneous_pressure_seconds, no increase beyond 0.1 s in extreme absolute constituent/allocation onset shifts; no added placement conflict or visible clipping/contradictory overlap. Require at least 10% pooled reduction in one predeclared target (above_25_cps count, under_1s count, or high_simultaneous_pressure_seconds) across all 5 cases and both formats with other gates passing. Preserve per-case and per-format deltas/denominators. Compare actual real-frame baseline/treatment at same retained dense overlap, one long-recording reported placement conflict interval and letterbox/ultrawide positive controls, with exact media/stream/time/font/libass; retain paired private images and observed geometry; do not claim objective bbox change without corresponding original frames. Use actual retained slice1 FFmpeg invocation shapes from private evidence, substitute only candidate subtitle file and output path, private working directory; no extraction from unadmitted media. Negative or inconclusive treatment = NONPROMOTE/DEFER; keep existing default scheduling and user-facing bounded controls, no retuning or favorable-case selection. No linguistic quality claim, no model inference, no new scheduler algorithm in this candidate.

## T5 — evidence and delivery
Evidence matrix (required unless expressly conditional):
Q1 source/runtime/build: exact full commit/tree, diff, interpreter origins, candidate asset digests, build receipt; public sanitized.
Q2 native projection: FR canonical vs API full pagination count, allocation/finding digests, explicit JA incompatible, missing/tampered/stale rejection, raw checkpoint denial; sanitized aggregates plus bounded private receipt comparison, never raw model data.
Q3 offline path: actual queued child terminal, input/output contract SHA, observation digest, physical format hashes and byte/lineage validation, export equality, lifecycle/negative controls, no inference, no parent mutation; sanitized receipts; private original/dialogue not published.
Q4 browser: observed real video/ASS and SRT playback, review controls, UI rerender, asset identity, private screenshots if needed; BLOCKED if unavailable.
Q5 presentation: five-case frozen comparison, exact metrics/digests, gate disposition, actual matched frame witnesses, positive-control preservation; sanitized metric aggregate, private frame archive. No positive improvement claim if gate fails.
Q6 retention/admission/preservation: actual inventory, no deletion, upload cap and invalid admission, production PID/jobs/owner/registry unchanged, candidate process teardown; sanitized.
Q7 evidence integrity: exact manifest sizes/SHA256, archive safe member inventory, source commit vs evidence carrier separation, remote readback, friction. Central owns trusted full Verify and independent review; no duplicate CI. 
Publish only allowlisted aggregate JSON/Markdown in .handoff/issue-70/evidence/slice-2; manifest binds full executed commit/tree, parent, every payload's size/SHA256. No dialogue, media, paths containing private data, credentials, raw requests, tokens, full native checkpoints, unredacted logs, images or full job artifacts in Git. Private archive for necessary bounded screenshots/frames/receipt comparison, manifest and checksums; no raw model data. Verify safe member names, no symlinks/traversal/duplicates, exact manifest. Return absolute host archive path, bytes/SHA256/members for operator attachment. Preserve originals and old slice1 scratch. 
For permitted integration fix: record reason and complete diff, verify scope against staged design; one consolidated non-force source commit after exact remote-parent check. Rebind and rerun affected evidence at new source commit. No semantic changes or weakening, no new expectation. If remote advanced unexpectedly stop STALE. One sanitized evidence-only commit parent exact verified source head; verify git diff --cached --name-only and manifest before commit; git push origin HEAD:refs/heads/issue/70 only with exact parent verified immediately before push, no force; remote readback git ls-remote origin refs/heads/issue/70. Report source SHA/tree, evidence SHA/tree/parent, actual remote, Q1-Q7 PASS/FAIL/BLOCKED/PARTIAL, negative outcomes, source deviations, omitted private values, outstanding requirements. No PR, no merge/closure/deploy.
 
Canonical GHDEV-10 friction template (copy exact fields; no private content):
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
For nonempty ledger also return COMMANDS_MATCH_HANDOFF yes/no. Use native Git/Python/FFmpeg first; Serena/GitNexus/Probe only if a differentiated gap warrants it; RTK only if supported and raw evidence preserved. Do not bypass guard.

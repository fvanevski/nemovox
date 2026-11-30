# Issue #39 Slice 1 — frozen-input display composition

## Authority and scope
Accepted deployed main c5d19909778d9fc61a5991ad8f553917a66105d3; tree 6bfdea0d259e38ae1065ccb5fa5889c4a11c9e58. #37/#38 closed; #39 and #36 open. No Actions verification configured as of predecessor acceptance. One branch issue/39; no PR in this campaign. Candidate is an experiment, not promoted. Central owns all semantic changes.

The candidate clips discretionary padding from successive cues with the same known observed speaker label on any occupied lane, before ordinary lane choice; genuine concurrent distinct occurrences, even with the same label, retain current treatment. SPK_UNK is not evidence of common identity. SRT path unchanged. No change to selected English, connected-unit allocation, caption observations, rendering geometry, styling, model calls or resource lifecycle. The simpler no-stacking control runs the original scheduler with its existing false argument only via diagnostic script; no production flag. Compare three arms on identical frozen inputs; reject candidate if no useful net benefit. Evaluate placement/style mismatch from actual frames, not merely lane names. Do not locally invent an allocation or style optimizer; if still materially needed return minimal reproductions to Central.

LOCAL_AGENT_PRIMARY=build
REPOSITORY_VERIFY_AUTHORITY=local-verify
SEMANTIC_REVIEW_AUTHORITY=central-owned
MECHANICAL_REMEDIATION=allowed (canonical safe formatting only)
SEMANTIC_REMEDIATION=forbidden
REMOTE_UPDATE=allowed (one mechanical commit only, subject to exact-ref readback)
LOCAL_SUBSYSTEM_REMEDIATION=forbidden
EVIDENCE_REMOTE_UPDATE=forbidden
PR_CREATION=forbidden
MERGE=forbidden
DEPLOYMENT=forbidden
ISSUE_CLOSURE=forbidden

## 1. Prepare exact sources and private scratch
From authenticated OWNER=/workspace/nvidia-transcribe verify origin, owner status, installed deployment and current main; preserve untracked/ignored files and all jobs. Fetch refs before local object proof; use exact staged SHA from kickoff:
    git remote get-url origin
    git ls-remote origin refs/heads/main refs/heads/issue/39
    git fetch --no-tags --refmap= origin refs/heads/issue/39
    git rev-parse FETCH_HEAD
    git cat-file -t STAGED_SHA
    git fetch --no-tags --refmap= origin refs/heads/main
    git rev-parse FETCH_HEAD
    git cat-file -t c5d19909778d9fc61a5991ad8f553917a66105d3
Require exact ref matches; stop STALE if moved. Actual guard/tool corrections take precedence; report friction. Create unique ignored scratch using mktemp -d "$OWNER/outputs/issue39-slice1.XXXXXXXX" (ensure parent exists and permissions private); ROOT with CAND and BASE detached worktrees:
    git worktree add --detach "$CAND" STAGED_SHA
    git worktree add --detach "$BASE" c5d19909778d9fc61a5991ad8f553917a66105d3
Use actual values and workdirs for separate calls. Do not switch/reset/stash/clean owner. Read AGENTS.md. Prove both trees, full diff, worktree cleanliness, candidate imports. PY=$OWNER/.venv/bin/python and STUDIO_PY=$OWNER/.venv-studio/bin/python after authenticating actual paths and versions. No new dependency/model installation, GPU calls, service changes, model eviction, source-media modification or live deployment.

## 2. Freeze inputs BEFORE comparing arms
Locate actual completed current-deployment AWE and HOB jobs, plus independent ordinary/captionless or unavailable-caption control(s) already available. Authenticate each run/receipt against accepted c5d199... tree, actual native ledger, interpreted source, immutable primary MT, selected reviewed English/translation-unit membership, exact admitted render contract after overlays, presentation observations, original render configuration, episode stem, original ASS/SRT bytes and media identity. The #38 deployment acceptance documents a 12-occurrence fresh public job; it does not prove current-deployment full AWE/HOB jobs exist. Do not relabel old #36 archive or earlier v18 cases as v19/current. If current AWE/HOB are missing, execute on available authenticated current artifacts and report missing current pair as PARTIAL/BLOCKED; historical AWE/HOB may be secondary diagnostic arms with explicit origin, if compatible and already retained, not a substitute for current selected English. No ASR/MT/review/caption acquisition to fill gaps, no fabricated selection or new overlays. Preserve original job outputs and input bytes. Do not consume destination subtitles. Record frozen manifest before runs: run ID, producer SHA/tree/policy evidence, source and artifact digests, configuration including actual layout/font/size/limits, observation status, original export hashes, stem, source-media digest/stream, exposed vs independent case partition. Freeze whole recordings and preselect bounded windows from prior diagnostic evidence and ordinary/short/fast/connected/concurrent/captionless cases; do not label previously exposed cases blind. If observation is absent pass none, not invented geometry.

## 3. CPU deterministic checks
From CAND root using actual PY, explicit PYTHONPATH=src:. (verify imports nvidia_transcribe.subtitles and scripts.evaluate_display_schedule resolve here):
    PYTHONPATH=src:. PY -m compileall -q src/nvidia_transcribe scripts/evaluate_display_schedule.py
    PYTHONPATH=src:. PY -m pytest -q tests/test_subtitles.py tests/test_adaptive_presentation.py tests/test_connected_units.py tests/test_issue14_source_to_renderer.py tests/test_offline_rerender.py -m "not gpu"
    PYTHONPATH=src:. PY -m pytest -q -m "not gpu"
    PYTHONPATH=src:. STUDIO_PY -m pytest -q tests/test_studio_api.py tests/test_studio_export_api.py tests/test_studio_exports.py -m "not gpu"
Record exact imports, exits, skips, warning/failure details. No frontend rebuild required: no frontend changes. Resolve ordinary isolated path/runtime setup; no dependency updates or semantic changes. Run git diff --check BASE_SHA STAGED_SHA. If mechanical correction needed, record original diagnostics, apply only canonical value-preserving fix, inspect complete delta, run cheap gates; if live guard requires bounded publication Fresh-review and Verify child, run them; non-force push one commit only if remote issue/39 still matches exact admitted head, then re-admit and requalify affected/current gates. Do not change assertions or repair semantic failures locally. Continue unaffected evidence where possible.

## 4. Paired offline campaign
For EACH frozen recording run the SAME candidate script with actual paths and explicit workdir. For baseline and no-stacking control workdir BASE, PYTHONPATH=src:. points to BASE. For candidate workdir CAND. Example (omit --observations only if genuinely absent):
    PYTHONPATH=src:. PY CAND/scripts/evaluate_display_schedule.py --repo BASE --contract CONTRACT --config CONFIG --observations OBS --episode-stem STEM --output NEW_BASE_DIR
    PYTHONPATH=src:. PY CAND/scripts/evaluate_display_schedule.py --repo BASE --contract CONTRACT --config CONFIG --observations OBS --episode-stem STEM --no-sequential-stacking --output NEW_CONTROL_DIR
    PYTHONPATH=src:. PY CAND/scripts/evaluate_display_schedule.py --repo CAND --contract CONTRACT --config CONFIG --observations OBS --episode-stem STEM --output NEW_CANDIDATE_DIR
Use absolute script and input paths, previously absent output dirs. Prove renderer import from correct checkout; script checks it. Verify original baseline replay exact bytes in both formats (original stem avoids ASS title change); if discrepancy, reconcile original configuration, observation and render contract from authenticated receipts; do not change selected English or silently normalize outputs to claim byte equivalence. If baseline cannot reproduce, mark paired acceptance blocked; diagnostic results may be reported with limits. Each arm renders twice. Rehash frozen artifacts, compare actual per-format output and lineage. Run public offline rerender CLI through documented current interface on admitted artifacts in private scratch for baseline/candidate where compatible; inspect actual --help/current source, use original configuration, no services or models, verify outputs and receipts. Existing Studio tests cover public retrieval contract, no running Studio mutation. Current merged deployment public workflow is a later acceptance boundary, not this slice.

Compare cue counts, unique event IDs and occurrence IDs, full text ownership and order (grouped rows deduplicate by event ID; split fragments retain order; only documented typography/wrapping normalization), overflow/unrenderable and all disposition changes. Require SRT byte and lineage equality across arms; candidate must not introduce loss or overflow, unsupported source reassignment or invalid interval. Report duration/CPS distributions incl >20/22/25, short dwell, actual timing deviations from allocation and effective/native interval; peak simultaneous chars/cues/rates, pressure duration. For overlap, enumerate actual overlapping emitted event pairs once with event ids, overlap seconds, source interval evidence and observed labels from constituent rows. Distinguish genuine source concurrency using existing threshold, discretionary source-disjoint padding, ambiguous/near-threshold and same-label vs cross-label; do not equate a style or speaker label with verified identity. Use unique events not duplicate grouped rows; label pair-summed seconds separately from union wall time. Compare style, explicit position/bounds, conflicts, placement fallback, caption-region conflicts, overflow and actual frame evidence. Note candidate's same-label restriction may improve chronology but increase CPS; not automatic success. Compare current and simplest control, prefer simpler if it provides equivalent useful benefit. Examine connected allocation cases where rebalancing helps/hurts as diagnostics only; no semantic change or optimizer in local scope. Record material residuals, not every cosmetic discrepancy.

## 5. Bounded actual renderer comparison
Authenticate FFmpeg/libass, fonts and selected video stream. Sample same actual decoded frames across all three arms, including changed sequential tail, genuine concurrency, ordinary unaffected and caption-clearance case; use retained frames if source/time identity established. Use bounded private images; do not extract embedded subtitle tracks. Decode source video only, capture actual PTS with showinfo and reconcile seek/time origin, then render each arm onto same frame at verified ASS timeline T. From unique sample scratch, private simple filenames:
    ffmpeg -hide_banner -nostdin -ss T -i MEDIA -map 0:v:VIDEO_ORDINAL -an -sn -dn -vf showinfo -frames:v 1 frame.png
    ffmpeg -hide_banner -nostdin -i frame.png -vf "setpts=PTS+T/TB,ass=base.ass" -frames:v 1 base.png
    ffmpeg -hide_banner -nostdin -i frame.png -vf "setpts=PTS+T/TB,ass=control.ass" -frames:v 1 control.png
    ffmpeg -hide_banner -nostdin -i frame.png -vf "setpts=PTS+T/TB,ass=candidate.ass" -frames:v 1 candidate.png
Replace T and stream with actual verified values; do not mislabel requested seek as actual decoded PTS. Record actual pixel bounds/difference and viewing notes vs metadata conflict; same resolution/font/media time. SRT is separately assessed for chronology/readability, actual frame styling is ASS-specific. No human study or universal spatial guarantee.

## 6. Evidence and handback
One private self-contained archive, no GitHub dialogue/media/trace uploads. Include criterion-to-artifact manifest with paths, sizes and SHA256 and checksums; verify archive listing/manifest hashes and report actual path, size, hash. Include exact base/candidate source/runtime receipts, commands/exits/skips, frozen per-recording inventory, original output hashes and replay receipt, per-arm metrics and bounded private output/lineage necessary for audit, pair overlap/accounting and timing analysis, case partition and sampled source/rendered frames, public offline reproduction receipts, preservation and final exact-ref/status readback. Exclude full original media, model files, secrets, environment dumps, unrelated logs/backups. Keep private evidence and worktrees until Central adjudicates. No PR or issue mutations. Report RESULT=PASS_FOR_CENTRAL_ADJUDICATION | PARTIAL | BLOCKED | FAIL | STALE, separately CANDIDATE_BENEFIT=SUPPORTED | NOT_SUPPORTED | INCONCLUSIVE; no issue closure claim. Return per criterion statuses with missing evidence, regressions, residuals, recommended candidate disposition, full SHA/tree, actual mechanical commit if any and evidence mapping.

COMMAND_SHAPE_FRICTION (canonical):
    encountered: "no"
    events: []
    omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
For material events include scenario, requested_shape, effective_shape, rewrite_provenance (none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown), event_kind (pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other), execution_effect (not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown), correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict=yes|no|uncertain, durable_gap_candidate=yes|no|uncertain. Report recoveries too; sanitize values. Native/raw exact refs, diffs, failures and receipts; RTK only for routine filtering (use rtk proxy if current hook requires); Serena scoped semantic inspection, GitNexus derived read-only impact if useful, Probe supplemental, OpenViking bounded historical context only. Stop at this consolidated qualification; no new source design, services, inference, PR or deployment. Return actual evidence even if hypothesis rejected.

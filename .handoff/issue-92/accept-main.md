# #92 source-only activation and #93 C1 read-only evidence

Authority: operator approved the remaining execution sequence; #91 CLOSED with accepted established residual; #92 B1 model-only acoustic hypotheses deferred, B2/B2R nonpromotion retained; #94 merged, #92 OPEN pending operational acceptance. No repeat research. No #93 production changes. This is a combined host-bound build-role task, not a new research PR.

## Exact identities

- Repository fvanevski/nemovox; OWNER=/workspace/nvidia-transcribe; BASE=a63b64fb97020a869511f3f3d077126c1bcd298e; BASE_TREE=88b32b8f143371d5a66ea296a66b62dc3b157df5.
- TARGET=86d2630d5ef33d274d8dd1451e18e20add1bbe6a; TREE=51a24ed356e8307044f72a3ce1a0e7ac24268499. Sole parent BASE. Reviewed head 0d26d3c963d08b462a574a03e54f61bf61c966bc has identical tree.
- PR #94 review 6324349038, clean Codex receipt 7686636212; exact-head run 49204525446 and merged-main run 49206137821 PASS. Each 1133 backend/Studio and 16 frontend tests/build. Six new accounting regression cases executed. Reuse these; no full suite or extra fault injection.
- Historical D1/D2/D4/D5 mechanics from 0f298ac226b6fc1b0679100f832202594e92474b:.handoff/issue-88/deploy-main.md (blob 855cb6b2ace27fdfef69bd0a8aba41ffa7c95b6e) are applicable ONLY for preservation, identity, idle admission, safe activation, and evidence methods. Read exact object if needed. Do not execute its full-episode D3, R2, or prior activation commands with old hashes. This document controls.
- Accepted #88 job 1989d67ac1114950b1960f179699c954, original selected contract SHA256 cb60558c8d375892e26f5af0c88d13bec52dd0ada91506bc411548ec1dddcf71, original media SHA256 b0ffac39c3f6a638808d8c2829e70e855ef1399caf5b36c11c917daa5bb7ccdb, 237877482 bytes, stream 0, duration 1526.208s. Original ASS/SRT hashes bound by C1 script. Preserve all earlier jobs and evidence, including original failed job faf28db1d2b349ea8ec5148e3d9a1022 and its historical pending/terminal records. Never clear them.
- Prior runtime/pack/registry/lifecycle are accepted rolling identities, not permanent policy pins. Expected last observed runtime 48e41ab10114527dc2193915b9e005e1ac41dcf32b1efa677b0632682e456a2f, pack 7bc003cc38e087cd948caba1e297236577c14c076fbd853503aee3589530c072, registry 21cb005482b2d28fd894cc971e897c239d1a0a60b92b4fa6ae47803c01e50351, lifecycle 801694bacc872457a91688e091a5c2dc001f5e2765a26f2d31d973c0d845392f. Observe actual identity before activation, compare with applicable qualified evidence. Unexpected drift or unqualified intentional change blocks affected live execution, not independent C1. No model install/migration/engine work.

## D1. Host admission, preserve evidence

Antigravity ordinary build role; Codex CLI interchangeable (if using Codex, first inspect actual RTK instructions and use approved wrapper for literal commands). Commands below ordinary Bash with no assumption of a Codex wrapper. Agent performs permitted preparation. From OWNER:

    OWNER=/workspace/nvidia-transcribe
    TARGET=86d2630d5ef33d274d8dd1451e18e20add1bbe6a
    BASE=a63b64fb97020a869511f3f3d077126c1bcd298e
    TREE=51a24ed356e8307044f72a3ce1a0e7ac24268499
    cd "$OWNER"
    umask 077
    RUN=$(mktemp -d /workspace/nemovox-92-accept.XXXXXXXX)
    PY="$OWNER/.venv/bin/python"
    STUDIOPY="$OWNER/.venv-studio/bin/python"
    UNIT=nemovox-studio.service
    git status --porcelain=v1 --untracked-files=all
    git remote get-url origin
    git fetch origin main issue/92
    git rev-parse HEAD origin/main "$TARGET^{tree}" "$TARGET^"
    gh run view 49206137821 --repo fvanevski/nemovox --json headSha,status,conclusion,event,jobs
    git diff --name-status "$BASE" "$TARGET"
    systemctl --user show "$UNIT" -p ActiveState -p SubState -p MainPID -p InvocationID -p ExecStart -p WorkingDirectory

Authenticate checkout/source/config before actions; require exact remote main target and clean BASE or already exact TARGET. Refuse dirty/divergent or ambiguous ownership; do not reset/stash unrelated changes. Never deploy carrier branch. Materialize controlling script in private RUN using git show on exact carrier object, verify its blob. Use actual service effective env and canonical role/config/lease from prior accepted host receipts, verify against actual installed files and source. Canonical lock last observed /home/filip/.local/state/nemovox/model-lifecycle.lock; authenticate rather than guessing. Require all disk job records idle (API pagination insufficient), no queued/running job, positive nonblocking exclusive flock on actual regular owner-only canonical lock with O_NOFOLLOW and journal absent, no owned worker or active/listening port18082 (TIME-WAIT not ownership). Ensure normal model-stage capacity; previous expected Qwen admission >=27000 MiB free, retain embeddings if capacity admits. Never stop unrelated service/8001. No raw env/log/credentials in response.

Freeze private before inventory of all original app-owned job/upload/export artifacts including receipted destinations/absent markers, sizes and SHA256, original failed-job pending/terminal, actual media bytes, current configuration, lifecycle/registry, frontend dist and served asset hashes, old service PID/invocation/start/cwd/exe/argv and effective env identity. Use previously accepted D1 method and actual paths. No unrelated media scan. Preserve any current active user work; if idle or identity prerequisites fail, report BLOCKED and perform safe C1 independently against retained inputs.

## C1. Read-only #93 preparation (independent of D2/D3)

Use exact TARGET production imports; if not yet activated, isolate detached TARGET worktree in RUN, no dependency install. Verify actual imports (nvidia_transcribe.pressure_conditioning, studio_review, delivery_validation) resolve to target worktree, tree matches TREE, and no service client/start involved. Authenticate historical JOB at OWNER/outputs/studio/jobs/1989d67ac1114950b1960f179699c954 (or actual admitted job root from existing service). Execute once:

    git show "$CARRIER:.handoff/issue-92/c1-pressure-projection.py" > "$RUN/c1-pressure-projection.py"
    PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1 "$PY" "$RUN/c1-pressure-projection.py" --job "$HISTORICAL_JOB" --output "$RUN/c1"

WT=OWNER only if HEAD=TARGET and clean; otherwise create detached worktree at RUN/target using git worktree add --detach "$RUN/target" "$TARGET", WT="$RUN/target". CARRIER supplied in kickoff. Script uses actual physical events, canonical reconciliation and production primary preview (temporary scratch render), complete atomic blocks and bounded context. No model inference, no ASR, no reference subtitle inspection, no write to original jobs. Script is newly authored and not host-executed: record syntax/import/execution receipts. If its diagnostic projection fails, preserve exact exception and relevant retained inputs, correct only routine command/path issues; do not change source/algorithm/acceptance, report to Central without inference. C1 failure does not alone block independently admissible #92 deployment. Keep private C1 rows out of chat transcript/GitHub; attach archive. No claim that alternatives are meaning-equivalent until Central review. C1 prepares #93, not C2 qualification.

## D2. Source-only activation

If D1 passed, recheck idle, canonical lease/journal and preservation immediately before stopping. Stop only the idle Studio service, fast-forward clean BASE branch to TARGET (git merge --ff-only "$TARGET"; if authenticated detached BASE, git switch --detach "$TARGET"), read back exact commit/tree and clean source. If already TARGET, no redundant branch mutation. Restart only that service if fresh invocation not already proven. Do not change frontend, config, runtime, models, options or dependencies.

    systemctl --user stop "$UNIT"
    systemctl --user show "$UNIT" -p ActiveState -p MainPID
    # only after positive stop/readback and exact clean BASE:
    git merge --ff-only "$TARGET"
    git rev-parse HEAD 'HEAD^{tree}'
    systemctl --user start "$UNIT"
    systemctl --user show "$UNIT" -p ActiveState -p MainPID -p InvocationID -p ExecStart -p WorkingDirectory
    curl -fsS http://127.0.0.1:8765/api/health

Commands are conditional, not an unconditional pasted shell transaction. Verify fresh PID/start/invocation, actual /proc cwd/exe/argv, effective config/import paths, health/resource-status/translation-backends and actual GET served frontend asset bytes matching preserved dist. Record return codes and receipts. Verify source-only delta and all untouched runtime/settings/assets. Rollback only on positively idle pre-submission activation failure, using previous validated detached BASE and normal service restart; no branch rewind, no rollback or replay across active/unknown ownership. No second activation for luck.

## D3. One bounded ordinary public witness

No new quality experiment. Reuse accepted #88 media, fixed 180–240s exposed excerpt only, no reference subtitles. From authenticated original job request (source kind path), validate actual original MEDIA size/hash before cutting. Use same audio 0 and actual source stream; ensure permitted Studio media root. Prepare once in new OWNER/outputs/nemovox-92-witness.XXXXXXXX (not any previous artifact):

    CLIPROOT=$(mktemp -d "$OWNER/outputs/nemovox-92-witness.XXXXXXXX")
    ffmpeg -nostdin -v error -ss 180 -i "$MEDIA" -t 60 -map 0:V:0 -map 0:a:0 -sn -dn -c:v libx264 -preset veryfast -crf 20 -c:a aac -b:a 192k "$CLIPROOT/clip.mkv"
    ffprobe -v error -show_streams -show_format -of json "$CLIPROOT/clip.mkv"

Check actual clip duration ~60s, audio/video streams, SHA, original unchanged; no substitute excerpt or retry for content. If encoder absent, mechanically equivalent installed encoder allowed (record friction); no install. Clone exact original #88 successful job request using actual stored request and current JobRequest validation while disk idle, replacing source path with clip and retaining all original normalized options, export artifact set and approved export root OWNER/outputs/exports. Compare original/new request with source path difference only (export root may be normalized to same actual approved root). No hand-edited advanced semantic controls; ordinary balanced native specialist, zh→en, bilingual, auto source quality/review evidence, both ASS/SRT. Do not import studio_api when jobs active (module creates app). Read original request privately and stage immutable RUN/witness-request.json before submit. Validate expected options and allowed paths. Preserve prior C1 and source snapshots.

Recheck idle/no unknown attempt, capacity and live target identity. Start private producer monitor before submission; capture actual child process PID/start/exe/cwd/argv hashes and resource/lease observations incrementally (no full env or credentials). Issue exactly one POST:

    curl -sS -o "$RUN/submit.json" -w '%{http_code}\n' -H 'X-Nemovox-Request: 1' -H 'Content-Type: application/json' --data-binary @"$RUN/witness-request.json" http://127.0.0.1:8765/api/jobs

Record HTTP 202 and actual job ID. If ambiguous, reconcile durable state; no blind resubmit. Observe actual GET /api/jobs/{id} and disk job.json up to 1800s, terminal state complete required; if still active, return PARTIAL preserving identity, never cancel/repost. No full episode, no additional witness, no artificial invalid native response. Observe normal canonical bounded recovery only; unknown stays fail-closed.

At terminal validate via TARGET production code with actual job root:
    PYTHONPATH="$OWNER/src:$OWNER" PYTHONDONTWRITEBYTECODE=1 "$PY" - "$JOBROOT" <<'PY'
    import json,sys
    from pathlib import Path
    from nvidia_transcribe.studio_review import selected_snapshot,validate_physical_delivery,sha
    root=Path(sys.argv[1])
    raw,c=selected_snapshot(root)
    r=validate_physical_delivery(root,raw,c)
    print(json.dumps({"contract_sha256":sha(raw),"review_status":c["translation_review"]["status"],"formats":{k:{z:v[z] for z in ("state","event_count","sha256")} for k,v in r["formats"].items()}}))
    PY

Require at least one actual native review terminal, canonical source/MT/selected ownership validation, no completed_with_errors/resource blocker/salvage, only canonical validated explicit deferrals. Actual selected ASS/SRT physical reconciliation and nonempty outputs. Public GET preview, review?limit=1, artifacts, exports and actual artifact download bytes/hash; export plan exact and saved/already_saved with actual destination hash/readback and no overwrite. Compare original and effective request. Confirm no new automatic semantic route. Full raw transcripts/native responses remain private. Project scalar receipts and actual identity joins; not broad diagnostic dumps.

If a visual acquisition returns invalid naturally, reconcile actual rejected receipt where native diagnostic exists: schema nemovox-rejected-visual-terminal/v1, application_validity rejected, accounting_status native_terminal_retained or explicit unavailable, allowlisted native identity/work, no observation admission/cache/semantic use, no invented attempts. Distinguish actual retained ledger from historical or superseded native-only receipts; unknown work not zero. No forced rejected terminal. If none naturally observed, report NOT_EXERCISED_LIVE and reuse exact merged-main six regression receipts as deterministic qualification of changed rejection boundary. This is acceptable for scoped ordinary activation, not evidence of a live rejection. Do not modify production to force one.

## D4. Evidence and preservation

Compare current original file inventory to frozen preimage (all prior outputs and exports, failed-job markers, accepted media, config, dist, other services). Only authorized clip/new job/new exports and ordinary process metadata may differ. Verify actual terminal native/lifecycle release, canonical idle and no new pending unknown attempt; keep old failed marker unchanged. Capture GPU/owned unit and new job receipts. If any criterion fails/unknown, stop affected execution and report exact first failure, retained output and next safe recovery; continue independent read-only C1 when possible.

Required private evidence:
- admission.json: source/ref/tree/CI, actual idle/resource/config/runtime identities, actual preimage identities and comparisons; before/after inventories (hash/size/presence, path private).
- activation.json: exact source transition, service stop/start exits, old/new actual invocation/PID/start/import/health and served asset hashes; rollback if applicable.
- witness.json: exact request commitments, original vs new normalized options, clip hash/stream/duration, submit HTTP/job identity, actual process/terminal/lifecycle/physical and export receipts; native attempt identity/cost/status projection and rejected-terminal disposition; no raw dialogue in public summary.
- preservation.json and original before/after maps; all original keys compared; actual release/journal evidence.
- c1/c1-private.json and c1/c1-summary.json (or exact failure receipt); frozen actual physical identity and bounded source-relative diagnostic rows.
- friction.json; commands/exit codes, actual host/harness/provenance, omissions, terminal status.

Seal ONE private archive under RUN, with manifest of exact relative regular-member paths, sizes, SHA256 and final archive size/hash; no symlinks, raw credentials, env, model assets or media. Verify all member bytes/hash/inventory; attach to Central. Public handback only screened summary, status PASS_EVIDENCE / PARTIAL / FAIL / BLOCKED / STALE, hashes, job/activation identities, omissions. No remote writes, no issue closure, no #93 implementation. Preserve raw evidence locally. No need duplicate test suite or more inference solely to improve evidence. 

COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"

If nonempty, supply original command, corrected command, exact failure/guard reason and effect, state/retry safety, original/new evidence, omission reason. Routine authorized mechanical remediation allowed; source, authority, semantic defects or material scope change escalate.

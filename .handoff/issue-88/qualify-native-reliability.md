# Issue #88 — native reliability qualification, pre-promotion host phase

## Authority and stop boundary

The operator authorized Central staging and a bounded local execution phase for native execution reliability and verified-error recovery. No recovery, salvage, modification or replay of the original failed job. Following separate review/merge/promotion, the operator wants a NEW ordinary public Studio job on the same episode as E2E operational acceptance. Do not launch that full job in this pre-promotion phase. Do not close #88. Central owns all source, profile selection, review, GitHub writes, deployment authorization and acceptance.

This is a Build-equivalent host qualification task with Codex CLI (Antigravity or Claude Code equivalent where actual permission allows). All substantial application code, regression tests, configuration admission and native A/B runner are staged by Central. No source remediation delegated. Mechanical shell/path/permission adjustments within authorized scratch allowed; record friction. No engine source edits, external repo pushes/issues, engine installation/rebuild, dependency downloads, resident service changes, production config edits, marker cleanup, re-render, semantic tuning or extra empirical arms. Do not invent root cause from upstream #399. Source-to-binary binding remains UNVERIFIED unless actual build evidence establishes it. A bounded profile comparison may justify a reversible mitigation; it cannot prove universal reliability.

Base main 25a87b80cc9c9c87894344088e65c0226b7b3fd9 tree f16229634d425e4aa71ec9f60bc0e60a4ecc17a3. Exact candidate head/tree/instruction blob supplied in kickoff; verify they match fetched remote issue/88. Read candidate AGENTS.md and docs/model-resources/{CONFIGURATION,LIFECYCLE}.md. Original private evidence archive SHA256 7681ec487b8b5039a0ff3140246a717c8362b9cf25aaa22301c94b01eddb9980 (71651 B), manifest SHA256 c94538aa846e9ed03bdf5fd85a46c60ad82802fa61a70a869a0959f015ebdd7d, previous Central accepted. Preserve original job, original native session, original archive and all historical unknown intents without change. Original job faf28db1d2b349ea8ec5148e3d9a1022; original retained failed session /workspace/nvq4-_yk8zh6y, request-000008/failed-request.json SHA256 acb6d28ed2d0c9189c9e0d142285de038b5d5a27fa09100df3d41bf4fdaecf73; exact HTTP 500 error body and matching v33 start/error established. This is a positively failed historical execution, not permission to settle or delete its marker. Only read the original wire specimen for a new isolated, bounded diagnostic with a new journal. Do not extract the embedded English reference or use it in generation.

## Q1 — authenticate actual state and candidate

From /workspace/nvidia-transcribe, using Bash. If current harness requires RTK, observe actual policy and use its admitted route (prior incident Codex accepted rtk proxy; do not assume all harnesses same). Keep producer exits and actual commands. Use fresh scratch outside owner checkout. Confirm no concurrent Studio job or owned worker, actual lifecycle path and effective registry/CLI/Studio env; no need to stop idle Studio or resident embeddings. Operator controls resident model unloading if admission blocked, not agent. Do not stop external services or call 8001. Do not create a substitute lease.

    cd /workspace/nvidia-transcribe
    umask 077
    OWNER=$PWD
    PY="$OWNER/.venv-studio/bin/python"
    git remote get-url origin
    git rev-parse HEAD 'HEAD^{tree}'
    git status --porcelain=v1 --untracked-files=all
    git fetch origin refs/heads/main:refs/remotes/origin/main
    git fetch origin refs/heads/issue/88
    git rev-parse FETCH_HEAD
    git rev-parse refs/remotes/origin/main
    git rev-parse "$TARGET^{tree}"
    git rev-parse "$TARGET:.handoff/issue-88/qualify-native-reliability.md"
    RUN=$(mktemp -d /workspace/nemovox-88-qualify.XXXXXXXX)
    mkdir -m 700 "$RUN/host-private" "$RUN/evidence"
    git worktree add --detach "$RUN/candidate" "$TARGET"
    WT="$RUN/candidate"
    git -C "$WT" rev-parse HEAD 'HEAD^{tree}'
    git -C "$WT" status --porcelain=v1
    systemctl --user show nemovox-studio.service -p MainPID -p InvocationID -p ActiveState -p WorkingDirectory
    nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv
    nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
    ss -H -ltnp 'sport = :18082'
    ss -H -ltnp 'sport = :8001'

TARGET is the exact kickoff SHA, not a placeholder for latest. Fetch must precede remote target materialization. Authenticate current main equals base and exact candidate SHA/tree/instruction blob. No checkout reset/switch in owner. Verify .venv-studio interpreter existing; candidate PYTHONPATH="$WT/src:$WT" and actual imported files inside candidate. Use effective actual service environment only for relevant nonsecret path settings; never dump env or eval its contents. Determine exact registry/lifecycle/lock paths with candidate import and actual service env from /proc/PID/environ read privately; expected registry OWNER/configs/model-resources.local.json and lifecycle config as prior deployment (verify digest), ModelLifecycle(...).lock_path canonical. Set REGISTRY LIFECYCLE LOCK explicitly to admitted paths. Verify original registry digest 21cb005482b2d28fd894cc971e897c239d1a0a60b92b4fa6ae47803c01e50351, lifecycle digest 801694bacc872457a91688e091a5c2dc001f5e2765a26f2d31d973c0d845392f. Baseline runtime identity 48e41ab10114527dc2193915b9e005e1ac41dcf32b1efa677b0632682e456a2f. Engine /workspace/ninfer-qwen4/build/rtx5090-release/apps/ninfer-serve digest d6937ec4494504271832f45ed94e07230dcc6cfb43d1fab55da2936795913184; original config digest 3e0fa315796ea0874836ff4d745d900af0026907b616a81cd234a11528cc4332; pack digest 7bc003cc38e087cd948caba1e297236577c14c076fbd853503aee3589530c072. Engine observed clean source dc60e8e94c3562386389b3ded024223e7000ffd1 tree ef2251a80380402970e2b5b63dbd22d453d953fb. Read-only source/build metadata, driver/build provenance if available; no rebuild/download. Distinguish source identity from actual binary build proof. Stop if material drift; don't substitute new binaries, pack, registry or checkpoint. Check canonical idle lease/journal and no port 18082 listener, no concurrent job submissions. The actual resource manager owns all execution lease and release. Before dispatch require measured >=27000 MiB free; keep embeddings if capacity allows.

Freeze exact inventory (relative opaque path keys, size/hash) of original job and failed session before any execution. Preserve full original failure archive/marker hashes and all original 117 job/22 session files as observed, include differences if later legitimate data exists. Do not traverse symlinks or unrelated job trees; no media duplication. Record actual pre/post production source, unit invocation, effective registry/config hashes, original artifact inventory, port/GPU baseline. Never expose selected.toml or API key. Original session actual path may be unavailable; no reconstruction of missing specimen from summary, stop native A/B if missing, continue deterministic validation.

## Q2 — deterministic installed-source qualification

    cd "$WT"
    PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1 "$PY" -c 'import nvidia_transcribe.ninfer_messages_client as n; import scripts.qualify_native_error_recovery as q; print(n.__file__,q.__file__)'
    PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1 "$PY" -m pytest -q -ra \
      tests/test_ninfer_native_contract.py tests/test_ninfer_production_contract.py \
      tests/test_native_error_recovery_qualification.py tests/test_qwen4_rolling.py \
      tests/test_resource_lifecycle.py tests/test_owned_model_unit.py
    git diff --exit-code
    git diff --cached --exit-code

Capture actual producer outputs/rc; no pytest changes or skips. Central owns trusted full exact-head Actions, do not duplicate entire CI or rerun historical research. Focused tests exercise actual transport and journal with synthetic responses, not proof of live engine failure. Confirm the canonical subtitle pipeline opts into recovery and research callers do not. Check one additional physical attempt per bound checkpoint, same request cap and wire hash, same snapshot, fresh invocation, verified release, durable reservation; no retry on unknown, no generic HTTP500 retry, no repeat after prior correlated completion/length retry. Failure receipt immutable separate from prior successful terminal. Current successful response schema and atomic decisions untouched. If focused tests fail due source defect, return BLOCKED, no native A/B. Routine wrapper/path resolution allowed, don't edit production/candidate tests.

## Q3 — frozen engine-profile discrimination

Central authored scripts/qualify_native_error_recovery.py. Existing actual owned resource manager, transport, new separate diagnostic journals; no recovery flag on diagnostic calls. No application source changes, no old job execution. The source used to create the original failure was current upstream master; exact engine diagnostic matches Neroued/ninfer#399 but actual grammar state/token unavailable; don't assume speculative cause. Upstream docs/startup-configuration.md at exact engine commit supports explicit [speculative] backend="none"; candidate changes only that parsed table in private temporary config. Same binary/pack/other engine settings, exact distinct runtime identities. Actual startup engine backend and draft window are positively checked before inference. No implicit runtime fallback. Original TOML unchanged.

Fixed experiment: one arm DFlash2 7 adaptive, one arm none, each fresh owned session, each in fixed order:
1. disabled-thinking tiny enum positive control (512 output cap, exact expected JSON).
2. authored 11-owner structured control, Unicode/escapes/array bounds, bounded thinking 1024 xhigh 8192 cap, exact expected object (structural, not semantic study).
3. exact private original failed comparison wire bytes (11 owners/12 occurrences; 8192 cap, 1024 thinking xhigh). Canonical roundtrip must match the original wire bytes, actual keyed comparison ownership and returned complete decision geometry verified; no judgment of semantic quality. No new output generation reference supplied.

Max 6 physical POSTs, 33792 output-token reservations, one session per profile, admission wall 1800s (no more dispatch beyond it; a started request retains original timeout 600s, no unsafe cancellation or replay); measure total wall, work where available and failure unknown usage. No length retries, no verified-error retry in this comparative diagnostic. A verified error or structural control failure stops that arm, remaining cases unexecuted and accounted. Next arm only after positive owned release and no unknown pending; unknown/ambiguous outcome stops entire campaign. Prior raw request is a newly authorized diagnostic specimen, not resubmitting failed historical job. Original incident intent remains unchanged. No favorable resampling. Baseline failure reproduction is not required for diagnostic completeness, but required for a strong observed failure-vs-success discriminator; if both pass report inconclusive engine cause. If no-spec is the only structurally complete arm while DFlash2 reproduces verified grammar failure, nominate profile only for Central scoped promotion review; compare paired successful control wall costs, flag >3x or admission limit breach. If both fail or no-spec fails controls, don't nominate. If both pass, retain DFlash2 as default with application recovery candidate; do not assert engine fixed. If any material drift/unknown, fail closed. No speculation-switch inside a job.

    cd "$WT"
    INCIDENT=/workspace/nvq4-_yk8zh6y/request-000008/failed-request.json
    PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1 "$PY" scripts/qualify_native_error_recovery.py \
      --expected-commit "$TARGET" --incident-request "$INCIDENT" \
      --registry "$REGISTRY" --lifecycle "$LIFECYCLE" --lock "$LOCK" \
      --output "$RUN/host-private/native-ab" --execute

Use actual producer exit and incremental plan/arm/case receipts. Nonzero expected on blocked/unknown; distinguish execution status from profile finding. Do not redispatch on foreground timeout, retain original process task identity and observe terminal. Actual runner stores raw private inputs/logs before cleanup and terminal receipts; no public raw bytes. Verify result hashes and original journal preservation. For each profile bind actual startup projection to raw server_start line hash, request to exact frozen wire/intent hash, HTTP response to native start/error/done receipt, actual native terminal and fresh owned unit release. Preserve error message hash, IDs, cap and unknown work separately; do not treat native_error as successful usage. Full private raw logs remain host-private. On error during runner before summary, recover already persisted evidence, no rerun. No additional live calls or engine patch.

## Q4 — preservation and handback

After Q3 repeat original job/session inventory and production config/source/unit/port/GPU observations using same algorithm; original pending remains, original terminal unchanged. Verify candidate/owner state unchanged, runtime baseline unchanged, no new selected ownership journal/listener 18082 or pending intent in successful/verified-error arm (unknown pending preserved if failure). Resident route unchanged within observations; no probes to resident HTTP. If normal release fails, stop and return exact evidence; do not manually recover unknown units or clear journal. Keep scratch and all raw artifacts.

Deliver one screened private archive "$RUN/issue88-native-reliability-evidence.tar.gz" mode0600. Criteria-to-evidence matrix:
- Q1 identity.json (candidate head/tree/blob, actual preflight, exact source/runtime/registry/lifecycle commitments, actual interpreter imports, lease/admission and owner state; host-observed source/binary distinction; original preimage map).
- Q2 focused-tests.log + deterministic-receipt.json (actual command/workdir/environment selectors, rc, test counts, failure output; exact target). Central will correlate CI independently.
- Q3 plan.json and summary.json projected from original runner files; retain actual request/response hashes, per-arm startup projections, native start/done/error allowlisted field projections and raw-line SHA256, correlated terminal/error and actual lifecycle receipts, frozen controls commitments and explicit unavailable/unexecuted records. Include actual safe error body if matches expected fixed grammar failure; otherwise hash/safe error code only. Record paired cost comparison, no missing work imputed. Raw request/response/native log/candidate TOML/credentials/hidden reasoning/private dialogue/token arrays stay host-private. No full media. Include diagnostic source findings with exact paths/line ranges if actually inspected; no root cause claim from repeated success. Do not edit runner receipts. Provide screened copies with original digest/field projection distinctions.
- Q4 preservation.json and full original pre/post inventories (opaque relative path keys, lengths/hashes), final ownership/port/GPU, actual runtime unchanged, original failure preserved. Archive manifest.json mapping every payload to size/hash, criterion and source commitments; friction.yaml. Screen for credentials, unrelated private paths, raw model thinking and full dialogue. Verify exact member inventory and every payload hash with Python tarfile; regular files only, no duplicate, traversal, symlink or absolute paths. Archive only evidence dir, not host-private. Private attachment to Central, no GitHub writes. Include archive size/hash/manifest hash, terminal PASS_EVIDENCE/PARTIAL/FAIL/BLOCKED/STALE, actual observed A/B disposition, producer rc, runtime profile nomination (or none), limitations and original-job preservation.

COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"

Nonempty events: scenario, requested_shape, effective_shape, rewrite_provenance, event_kind, execution_effect, correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate; actual harness and command task IDs/rc. Preserve observations immediately; TIME-WAIT is transport residue, not active owned listener/pending intent. Keep raw sample identity independent of summary. No second run to recover missing evidence.

Stop at handback. Central adjudicates engine-profile evidence, reviews exact-head PR and performs separate integration gate. After later authorized host promotion, NEW Studio job on original media (not old failed job/checkpoint), same normal zh/en specialist balanced bilingual source_quality=auto review_evidence=auto and actual original render/export preferences. Required ordinary complete review (explicit supported evidence deferrals may remain; no completed_with_errors, no salvage), actual ASS, physical lineage and export hash, authenticated release/no new unknown intent, original preservation. No semantic scoring until successful output frozen. That is not part of this qualification phase.

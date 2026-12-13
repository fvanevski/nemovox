# Issue #86 — authenticated owned Qwen4 and unexecuted pressure pairs

## Authority, carryover, and stop boundary

Local intent: evidence, remote-inference Codex CLI preferred (Antigravity interchangeable); record actual harness. Caller-owned disposable worktree and private scratch preparation expressly authorized for ordinary harnesses, not an override of OpenCode evidence permissions. Kickoff binds exact branch/head/tree/blob. Read target AGENTS.md, docs/ADAPTIVE_MECHANISM_SELECTION.md and docs/model-resources/LIFECYCLE.md. Preserve issue/86, draft PR #87, main, owner checkout and deployed application.

Original qualification at 113d8a57009598346d21595cdd4bb17c8a217663 FAILED. Original private archive /tmp/nemovox-issue86.JsII7bKG/issue86-pressure-evidence.tar.gz, 82410 bytes, SHA-256 7b106bef8ee66a72de23ffbd2161a8e48bac8a3316032fef692fbf2b82fb621d. Both FR-equivalent arms dispatched, control settled, treatment UNVERIFIED_NO_REPLAY. Neither may be replayed. Preserve original archive, scratch, checkpoints, unknown intent, diagnostic evidence and runtime. Manual restoration was not canonical release. Foreign client attribution sufficient: Hindsight via LiteLLM targeted resident port 8001 while resident LLM intentionally unloaded. This is expected. Do not investigate/modify Hindsight, hooks, memory banks, LiteLLM, resident route, NInfer installation or operator config. Operator manages resident LLM unloading/restoration through existing approved workflow outside this handoff.

Operator launch authorizes one bounded continuation on the authenticated candidate route: JA equivalent auto/off, ZH protected off/auto, FR protected auto/off. Candidate non-generating readiness/authentication probes authorized. No other generation, ASR/MT, proposal inference, visual/acoustic acquisition, external judge, #80/Tranche A rerun, threshold or stimuli changes, favorable-result resampling, source edits, commit/push, PR creation, merge/deployment/default activation/closure. No unrelated GPU service eviction. Do not park Hindsight. Conflicting owned-port listener or another active job: stop, never displace/substitute. Routine host-bound setup/path/permission/command recovery authorized; no substantive source repair. Stop on auth/ownership/runtime identity/unknown-attempt failure. Never replay a dispatched attempt, including under new scratch/harness.

## Exact identity and host preparation

Use Bash, set TARGET_SHA, TARGET_TREE, INSTRUCTION_BLOB from kickoff and OWNER=/workspace/nvidia-transcribe. Verify actual launch directory. Native Git; respect live harness policy, log material rewrite/guard friction, never bypass denial. Carry variables explicitly between shell calls. Record owner HEAD/status before and after, unrelated dirt untouched.

    git -C "$OWNER" remote get-url origin
    git -C "$OWNER" status --porcelain
    git -C "$OWNER" rev-parse HEAD
    git -C "$OWNER" fetch origin refs/heads/issue/86
    git -C "$OWNER" rev-parse FETCH_HEAD
    git -C "$OWNER" ls-remote origin refs/heads/issue/86 refs/heads/main
    git -C "$OWNER" cat-file -t "$TARGET_SHA"
    git -C "$OWNER" rev-parse "$TARGET_SHA^{tree}"
    git -C "$OWNER" rev-parse "$TARGET_SHA:.handoff/issue-86/continue-pressure-isolated.md"
    git -C "$OWNER" show "$TARGET_SHA:AGENTS.md"

Require origin fvanevski/nemovox, fetched/remote issue ref exact target, commit/tree/blob match, main 6a325c29e4efb9112a4b50425edbee9415e14ce1; movement STALE before native work. No owner branch reconciliation. Collision-safe private scratch:

    umask 077
    SCRATCH_ROOT=$(mktemp -d /tmp/nemovox-issue86-isolated.XXXXXXXX)
    stat -c '%U %a %n' "$SCRATCH_ROOT"
    mkdir -m 700 "$SCRATCH_ROOT/private"
    git -C "$OWNER" worktree add --detach "$SCRATCH_ROOT/candidate" "$TARGET_SHA"
    WT="$SCRATCH_ROOT/candidate"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    PRIOR=/tmp/nemovox-issue86.JsII7bKG/issue86-pressure-evidence.tar.gz
    OLD_REGISTRY="$OWNER/configs/model-resources.local.json"
    if [ -n "$NEMOVOX_MODEL_RESOURCES" ]; then OLD_REGISTRY="$NEMOVOX_MODEL_RESOURCES"; fi
    REGISTRY="$SCRATCH_ROOT/private/candidate-registry.json"

Prove exact clean WT head/tree, actual interpreter and module __file__ provenance under WT, original archive hash/size. If old archive path differs, recover exact original file by digest, not a regenerated output; if canonical interpreter differs, admit actual existing interpreter, no install. Source template unchanged. Candidate registry copy only; migrate explicit old endpoint for each ninfer_qwen4 resource (including inherited qwen4_local adapter) to dedicated 18082; preserve all unrelated JSON values and source registry. Reject unexpected explicit endpoint. No raw registry or key disclosure. Run from WT with PYTHONPATH="$WT/src:$WT" and PYTHONDONTWRITEBYTECODE=1:

    cd "$WT" || exit
    export PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1
    "$STUDIO_PY" - "$OLD_REGISTRY" "$REGISTRY" <<'PY'
    import json, os, sys, copy, hashlib
    from pathlib import Path
    from nvidia_transcribe.model_resources import load_model_resources
    from nvidia_transcribe.selected_models import QWEN4_ENDPOINT
    source, target = map(Path, sys.argv[1:])
    raw = source.read_bytes()
    before = json.loads(raw)
    after = copy.deepcopy(before)
    for name, spec in after.get("resources", {}).items():
        if (spec.get("adapter") == "ninfer_qwen4" or
                (name == "qwen4_local" and "adapter" not in spec)) and "endpoint" in spec:
            assert spec["endpoint"] in ("http://127.0.0.1:8001/v1", QWEN4_ENDPOINT)
            spec["endpoint"] = QWEN4_ENDPOINT
    fd = os.open(target, os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(after, f, indent=2)
        f.write("\n")
    assert source.read_bytes() == raw
    cfg = load_model_resources(target)
    review = cfg.resolve("translation_review", require_local_paths=True)
    vision = cfg.resolve("visual_inspection", require_local_paths=True)
    assert review.endpoint == QWEN4_ENDPOINT and vision.fingerprint() == review.fingerprint()
    print("original_registry_sha256="+hashlib.sha256(raw).hexdigest())
    print("candidate_registry_sha256="+hashlib.sha256(target.read_bytes()).hexdigest())
    print("candidate_binding="+review.fingerprint())
    PY

Remove Markdown code-block indentation when executing heredoc (closing PY at column 1). Record sanitized endpoint-only edit inventory. No live config mutation. Verify actual GPU >=27000 MiB free, resident LLM unloaded by operator, no conflicting active job. Passive observations: nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv; nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv; ss -H -ltnp 'sport = :8001'; ss -H -ltnp 'sport = :18082'; ss -Htnp '( sport = :18082 or dport = :18082 )'. 18082 must be free. No inference to 8001. Use existing effective lifecycle lock (default ~/.local/state/nemovox/model-lifecycle.lock), never alternate lock. If historical journal persists, inspect digest, v1 schema, prior unit prefix nemovox-qwen4-fedc198e, owner death and absent unit with systemctl --user show. Retain sanitized identity and absence evidence. If unrelated/live journal/unit, stop. If already absent, record. Canonical recovery of the known absent historical unit allowed under same lease, never manual deletion or removal of native attempt marker. Recovery before inference after CI/preflight below, with 8001 unbound (historical journal retains original port).

## Verification and one native invocation

Read exact-head trusted Deterministic verification via gh run list --repo fvanevski/nemovox --commit "$TARGET_SHA" --workflow "Deterministic verification" --event pull_request --json databaseId,headSha,status,conclusion,event,url. Read actual run/jobs via gh run view RUN_ID --repo fvanevski/nemovox --json headSha,status,conclusion,event,jobs,url. Require exact head successful backend and frontend. If pending, bounded timeout 300 gh run watch RUN_ID --repo fvanevski/nemovox --exit-status and re-read; no dispatch/rerun. Failed/unavailable gate blocks inference. No duplicate full suite.

No-inference preflight:

    bash -c 'cd "$1" || exit; umask 077; export PYTHONPATH="$1/src:$1" PYTHONDONTWRITEBYTECODE=1; if "$2" scripts/qualify_issue86_pressure.py --root "$1" --commit "$3" --registry "$4" --prior-failure-archive "$5" --output-dir "$6" --preflight-only >"$7" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$STUDIO_PY" "$TARGET_SHA" "$REGISTRY" "$PRIOR" "$SCRATCH_ROOT/private/preflight" "$SCRATCH_ROOT/private/preflight.log"

Require four measured opportunities and adequate bypass; preflight alone never dispatches inference. If historical journal exists and exact CI/preflight pass, canonical recovery once:

    bash -c 'cd "$1" || exit; umask 077; export PYTHONPATH="$1/src:$1" PYTHONDONTWRITEBYTECODE=1; "$2" -c "from nvidia_transcribe.resource_lifecycle import ModelLifecycle; m=ModelLifecycle(); r=m.reconcile_idle_owned(); print(r); assert r=={\"status\":\"idle_reconciled\"} and not m.selected_journal.exists()"' _ "$WT" "$STUDIO_PY"

Record exit and before/after journal/port/GPU readback, stop on failure, preserve journal. Recheck remote head and port/capacity. One actual native command, fresh absent leaf:

    bash -c 'cd "$1" || exit; umask 077; export PYTHONPATH="$1/src:$1" PYTHONDONTWRITEBYTECODE=1; if "$2" scripts/qualify_issue86_pressure.py --root "$1" --commit "$3" --registry "$4" --prior-failure-archive "$5" --output-dir "$6" >"$7" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$STUDIO_PY" "$TARGET_SHA" "$REGISTRY" "$PRIOR" "$SCRATCH_ROOT/private/native" "$SCRATCH_ROOT/private/native.log"

If harness foreground timeout shorter than campaign, use supported single long-running/background task (actual command unchanged); retain task ID/real terminal exit/log. Never redispatch after timeout/harness switch without reconciling existing task. Stop on producer failure, preserve all partial evidence. A purely mechanical setup/path error may be corrected only after positive proof no native dispatch or ambiguous resource transition occurred, fresh leaf and retained first evidence. Do not retry failed auth or source/ownership defects.

Candidate readiness checks require 401 for missing and wrong credentials on /v1/models, /v1/messages, /v1/chat/completions (negative POSTs deliberately invalid non-generating bodies); authenticated models=200, fresh native log with no unauthorized starts, canonical authenticated comparator settles exact terminal; each arm's owned release before next. No extra HTTP probes or header capture. Current installed binary/checkpoint/source template/source observation must match original (transport identity intentionally differs). Campaign limits 3 reservations/arm, 18 total, 420 admitted native seconds, 240000 work tokens, 1080 elapsed seconds. Full original per-arm ceilings reserved for both attempted arms. FR-equivalent pair never executed again. Same frozen stimuli and order; source, matched payload, no-replay, checkpoint zero-call, native identity, SRT/ASS reconciliation, cost and physical protections unchanged. Result remaining_mechanical_screen is descriptive subset evidence only, original_full_promotion_eligible=false, status CONTINUATION_COMPLETE_FOR_CENTRAL_REVIEW. No full original PASS or automatic promotion. Negative/no gain/adverse outcomes are valid stop evidence.

## Evidence matrix and delivery

- Admission: origin/ref/head/tree/instruction blob, actual harness/interpreter/module provenance, clean WT, exact-head CI run and job outcomes, original archive digest/size, original and candidate registry hashes/limited edit inventory, current admitted runtime and original unchanged asset identity.
- Isolation/release: initial/final port 8001/18082, GPU/owned process/lease, historical journal canonical recovery or already absent, actual per-arm endpoint/authentication_checks receipt, native start/done bytes/identity/hash joins, owned release and final listener/cgroup/journal status. Probe receipts establish actual rejected invalid requests and authenticated readiness, not security against malicious same-UID file access. No secret-bearing headers/config.
- Native and delivery: preflight/cases/plan/runtime observation, matched proposal and actual comparator request/response, every intent/terminal/failure, exact native start/done lines and cost receipts, report/selected/checkpoint/replay/delivery, actual SRT and ASS, pair/result if generated. Actual gains/protected loss/ratios, Central independent semantic adjudication pending. Preserve partial and unknown evidence; no cross-run aggregate promotion.
- Stop: real producer exit(s), task IDs, attempted/completed pairs/arms, reservations/settled/unknown, before/after resources, original archive and unresolved intent unchanged, final remote and clean candidate/owner state.

Create fresh SHARE_ROOT="$SCRATCH_ROOT/share" (mkdir -m 700); copy screened required original evidence only. Exclude raw/candidate registry, selected.toml, Authorization headers, API keys, weights, unrelated host/Hindsight logs/media/jobs, symlinks. Screen failed runtime logs for credential values locally without printing them; retain originals privately, provide hash/size and separately labeled sanitized projection if unsafe to export, mark any missing required criterion. Manifest relative path, bytes, SHA256, source, criterion, excluding manifest itself. Archive outside SHARE_ROOT: tar -C "$SHARE_ROOT" -czf "$SCRATCH_ROOT/issue86-isolated-continuation-evidence.tar.gz" . ; verify tarfile member types, relative nontraversing paths, exact manifest hashes/sizes/completeness. Return SHA-256/size/path, attach private archive in Central chat (operator can attach); no GitHub publication. Preserve WT/evidence until adjudication.

Return STATUS=CONTINUATION_COMPLETE_FOR_CENTRAL_REVIEW | BLOCKED | FAIL | STALE, EXACT_HEAD_VERIFY, OLD_JOURNAL_DISPOSITION, OWNED_ENDPOINT_AUTHENTICATION, NATIVE_ATTEMPTS_SETTLED/UNKNOWN, OWNED_RELEASE, REMAINING_PAIRS_COMPLETE, ORIGINAL_FULL_PROMOTION_ELIGIBLE=false, REMAINING_MECHANICAL_SCREEN, actual costs/gains and limitations, archive identity. Canonical friction ledger even on failure:

    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"

Nonempty events: scenario, requested_shape, effective_shape, rewrite_provenance (none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown), event_kind (pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other), execution_effect (not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown), correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate. Distinguish source failure from shell friction. Stop at evidence delivery; Central owns adjudication and promotion.

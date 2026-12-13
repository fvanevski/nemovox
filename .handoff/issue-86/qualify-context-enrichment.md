# Issue #86 — P1 retained-batch context coverage qualification

## Authority and stop conditions

Central-authored qualification only; ordinary production review and its defaults unchanged. Remote-inference Codex CLI preferred, Antigravity or capable Claude Code interchangeable; actual harness recorded. Intent=evidence. Ordinary caller-owned detached worktree and private scratch setup authorized; not an OpenCode evidence-role permission override. Bind exact target commit/tree/instruction blob supplied by kickoff. Read AGENTS.md and docs/ADAPTIVE_MECHANISM_SELECTION.md P1 assessment. Issue/86 and draft PR #87 only. No source repair, push, PR, merge, deployment, new default, new semantic policy, provider/model/host config changes, downloads, ASR/MT/proposal generation, new acquisition, historical failed replay or research cascade. Hindsight and LiteLLM untouched; resident LLM's temporary unavailability is normal. Native qualification may execute only if exact trusted Verify and all producer admission gates pass. User launch authorizes this single bounded conditional execution, not a repeat or replacement campaign.

Retain all prior #86 failures and artifacts, including original unknown native intent. M15 nonpromotion remains settled. No prior #86 pair or #78 scored owner rerun. Only bounded metadata inventory of existing completed original jobs, no broad media/host search, no fresh recording preparation. Unknown lineage excludes; lack of independent exposure proof is development-only, never label independent by absence. Central adjudicates semantics; agent provides actual host provenance and mechanical evidence, not quality judgments.

## Exact worktree

Use Bash. OWNER=/workspace/nvidia-transcribe; set TARGET_SHA, TARGET_TREE, INSTRUCTION_BLOB from kickoff. Verify origin, owner status/HEAD, fetch before object proof:

    git -C "$OWNER" remote get-url origin
    git -C "$OWNER" status --porcelain
    git -C "$OWNER" rev-parse HEAD
    git -C "$OWNER" fetch origin refs/heads/issue/86
    git -C "$OWNER" rev-parse FETCH_HEAD
    git -C "$OWNER" ls-remote origin refs/heads/issue/86 refs/heads/main
    git -C "$OWNER" rev-parse "$TARGET_SHA^{tree}"
    git -C "$OWNER" rev-parse "$TARGET_SHA:.handoff/issue-86/qualify-context-enrichment.md"

Require origin fvanevski/nemovox, target exact, main 6a325c29e4efb9112a4b50425edbee9415e14ce1. No owner branch switch/reconcile. Require current exact head successful pull_request Deterministic verification backend and frontend:

    gh run list --repo fvanevski/nemovox --commit "$TARGET_SHA" --workflow "Deterministic verification" --event pull_request --json databaseId,headSha,status,conclusion,event,url
    gh run view RUN_ID --repo fvanevski/nemovox --json headSha,status,conclusion,event,jobs,url

If pending, bounded timeout 300 gh run watch RUN_ID --repo fvanevski/nemovox --exit-status, re-read; no dispatch/rerun. Failed/missing gate blocks. Fresh private scratch:

    umask 077
    SCRATCH_ROOT=$(mktemp -d /tmp/nemovox-issue86-context.XXXXXXXX)
    stat -c '%U %a %n' "$SCRATCH_ROOT"
    git -C "$OWNER" worktree add --detach "$SCRATCH_ROOT/candidate" "$TARGET_SHA"
    WT="$SCRATCH_ROOT/candidate"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    cd "$WT" || exit
    export PYTHONPATH="$WT/src:$WT" PYTHONDONTWRITEBYTECODE=1

Authenticate clean candidate/head/tree and Python/import provenance (scripts.qualify_context_enrichment, scripts.context_enrichment_admission, nvidia_transcribe.translation_review, nvidia_transcribe.review_execution, nvidia_transcribe.subtitles). Use existing interpreter, no install. Carry actual variables across separate shell calls. Record command exits and owner state. Mechanical path/command errors before any dispatch may be corrected within same authority; retain evidence, no source mutation, no repeat after unknown execution.

## Phase A: bounded inventory and CPU-only admission

Resolve effective actual Studio jobs directory using current host service configuration (default "$OWNER/outputs/studio/jobs", NEMOVOX_STUDIO_JOBS override; do not print environment/credentials). No other directory search. Run:

    "$STUDIO_PY" scripts/context_enrichment_inventory.py shortlist --jobs "$JOBS" --output "$SCRATCH_ROOT/shortlist.json"

This inspects at most 128 job metadata records in fixed ascending ID order and shortlists at most 8 without reading translated content or outcome labels. Before inspecting any actual comparison data, create "$SCRATCH_ROOT/attestations.json" (0600) with this schema, one record for EVERY shortlisted job (including excluded); source paths remain local. The agent's role here is factual provenance extraction only. Use actual job metadata and already known lineage/exposure records; do not invent originality or independence. No replacements outside shortlist; do not pick on text/quality outcomes. Use path-free concrete basis descriptions and known previously independently scored occurrence IDs; if prior exposed job's scored owners cannot be excluded reliably, mark lineage unknown_or_derived for exclusion and record actual reason in lineage_basis (do not label original provenance false; this value is the exclusion category). Known #78/#80/#86 prior qualification artifacts are not inventory substitutes. Example shape, replace placeholders, not literal example values:

    {
      "schema": "nemovox-issue86-context-enrichment/v1",
      "shortlist_sha256": "actual full digest",
      "jobs": [{
        "job_id": "actual shortlisted ID",
        "lineage": "original_recording",
        "lineage_basis": "actual provenance evidence; no private paths",
        "exposure": "development_only",
        "exposure_basis": "actual bounded exposure checks and uncertainty",
        "known_scored_ids": []
      }]
    }

For unknown/derived/unadmitted lineage choose "unknown_or_derived" and actual explanation; complete the remaining fields with actual values if applicable. Independence requires positive prior-exposure evidence and novel owner/recording-family admission; unknown is development_only, not an automatic exclusion solely for lack of population-generalization evidence. Actual media is hashed and compared in producer prepare; lineage relation remains host-attested. Use sha256sum and then:

    SHORT_SHA=$(sha256sum "$SCRATCH_ROOT/shortlist.json" | cut -d ' ' -f1)
    "$STUDIO_PY" scripts/context_enrichment_inventory.py seal --shortlist "$SCRATCH_ROOT/shortlist.json" --shortlist-sha256 "$SHORT_SHA" --attestations "$SCRATCH_ROOT/attestations.json" --output "$SCRATCH_ROOT/inventory.json"
    INV_SHA=$(sha256sum "$SCRATCH_ROOT/inventory.json" | cut -d ' ' -f1)

Only retain actual explicit artifact filenames from job metadata: output/translated.contract.json, output/translation.checkpoint.json, output/translation-review.checkpoint.json. No manual checkpoint construction. No prior unknown or pending marker clearing. Prepare a private candidate registry (only if eligible metadata inputs present; otherwise may pass absent registry path, producer does not open it on defer). Source owner registry default "$OWNER/configs/model-resources.local.json" or actual effective NEMOVOX_MODEL_RESOURCES. Keep owner and deployed file unchanged. Create only private copy, edit only recognized ninfer_qwen4 explicit endpoint from 8001 to 18082; preserve all other values/omission, no key. Verify before/after original digest and candidate fingerprint. Use this exact isolated Python command (HEREDOC end marker column 1; strip Markdown indentation):

    OLD_REGISTRY="$OWNER/configs/model-resources.local.json"
    if [ -n "$NEMOVOX_MODEL_RESOURCES" ]; then OLD_REGISTRY="$NEMOVOX_MODEL_RESOURCES"; fi
    REGISTRY="$SCRATCH_ROOT/candidate-registry.json"
    "$STUDIO_PY" - "$OLD_REGISTRY" "$REGISTRY" <<'PY'
    import json, os, sys, hashlib, copy
    from pathlib import Path
    from nvidia_transcribe.model_resources import load_model_resources
    from nvidia_transcribe.selected_models import QWEN4_ENDPOINT
    source, dest = map(Path, sys.argv[1:])
    raw = source.read_bytes()
    value = json.loads(raw)
    after = copy.deepcopy(value)
    for name, spec in after.get("resources", {}).items():
        if (spec.get("adapter") == "ninfer_qwen4" or
                (name == "qwen4_local" and "adapter" not in spec)) and "endpoint" in spec:
            assert spec["endpoint"] in ("http://127.0.0.1:8001/v1", QWEN4_ENDPOINT)
            spec["endpoint"] = QWEN4_ENDPOINT
    fd = os.open(dest, os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as fp:
        json.dump(after, fp, indent=2)
        fp.write("\n")
    assert source.read_bytes() == raw
    cfg = load_model_resources(dest)
    review = cfg.resolve("translation_review", require_local_paths=True)
    assert review.endpoint == QWEN4_ENDPOINT
    print("owner_registry_sha256="+hashlib.sha256(raw).hexdigest())
    print("candidate_registry_sha256="+hashlib.sha256(dest.read_bytes()).hexdigest())
    print("candidate_binding="+review.fingerprint())
    PY

Prepare CPU-only; if foreground timeout unsuitable use one supported long-running task, record ID and actual terminal exit, never redispatch on UI timeout:

    bash -c 'cd "$1" || exit; umask 077; export PYTHONPATH="$1/src:$1" PYTHONDONTWRITEBYTECODE=1; if "$2" scripts/qualify_context_enrichment.py prepare --root "$1" --commit "$3" --inventory "$4" --inventory-sha256 "$5" --registry "$6" --output "$7" >"$8" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$STUDIO_PY" "$TARGET_SHA" "$SCRATCH_ROOT/inventory.json" "$INV_SHA" "$REGISTRY" "$SCRATCH_ROOT/preflight" "$SCRATCH_ROOT/preflight.log"

Read plan/status/counts (not raw private dialogue in conversational output). Producer validates retained MOSS/MT and actual media, settled final ordinary comparison, immutable source/primary/candidate, exact prior advisory ledger, actual source-cited omitted whole rows, capacity and byte-equivalent reconstruction of ordinary request. At most 8 records per job/64 total; only complete initial proposal+comparison batches, no recovery/supplementary acquisition in selected batch; provider-configured jobs with no observed supplementary acquisition may qualify through exact snapshot-only nonacquiring provider replay. Prior acquired-observation dependent batches are outside this slice; never regenerate missing receipts. Preflight replays retained visible responses through canonical selection, validates exact prior selected allocation, tests treatment same-response equality and zero-call continuation. This is wiring proof, not semantic gain. Three disjoint eligible batches across at least two original families, at least one structural protected nonnominated comparison owner. Independently assess all owners later, not presume adequate. Fixed digest ordering, no choice by quality outcomes.

DEFER_NO_DISCRIMINATING_INPUT is a valid terminal result; **stop without native inference or extra inventory**. Return exact plan and evidence. If producer raises or plan not admitted: BLOCKED/FAIL, retain partial evidence, no rerun to force opportunities. Only PREFLIGHT_QUALIFIED permits Phase B. Actual runtime re-observed before plan freeze; no substitution if capacity changes.

## Phase B: one bounded native campaign, conditional

Require resident host LLM intentionally unloaded through operator's existing approved procedure, GPU free >=27000 MiB, no active conflicting NemoVox work, no listener/connection on 18082, no live selected ownership journal. Read-only nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv; nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv; ss -H -ltnp 'sport = :18082'; ss -Htnp '( sport = :18082 or dport = :18082 )'; ss -H -ltnp 'sport = :8001'. Inspect actual canonical lifecycle lock/journal path; do not probe by flock, acquire alternate lock, stop units or clear journals. Prior historical ownership journal was canonically recovered; unexpected persistent/active journal blocks. No Hindsight changes and no calls to resident route. Recheck GitHub head and CI, owner config hash and no active job immediately before run.

    PLAN_SHA=$(sha256sum "$SCRATCH_ROOT/preflight/plan.json" | cut -d ' ' -f1)
    bash -c 'cd "$1" || exit; umask 077; export PYTHONPATH="$1/src:$1" PYTHONDONTWRITEBYTECODE=1; if "$2" scripts/qualify_context_enrichment.py run --root "$1" --commit "$3" --inventory "$4" --plan "$5" --plan-sha256 "$6" --registry "$7" --output "$8" --confirm-live >"$9" 2>&1; then rc=0; else rc=$?; fi; printf "PRODUCER_EXIT=%s\n" "$rc"; exit "$rc"' _ "$WT" "$STUDIO_PY" "$TARGET_SHA" "$SCRATCH_ROOT/inventory.json" "$SCRATCH_ROOT/preflight/plan.json" "$PLAN_SHA" "$REGISTRY" "$SCRATCH_ROOT/native" "$SCRATCH_ROOT/native.log"

All three cases revalidated before first dispatch. One actual native comparison per arm, identical frozen proposal and ordinary findings selector; alternate order O/E, E/O, O/E. At most 6 comparison dispatches, 18 reservations (upper bound including existing request envelope; no extra qualification recovery request), 240 native seconds, 120000 work tokens, 900 elapsed seconds; observed overshoot stops further work, never kill/replay unknown request. Actual per-arm authenticated endpoint 18082 health/401/200, exact native wire/intent/terminal joins, actual release and GPU restoration required. Frozen retained proposals are replayed in process, NOT new native generation; canonical report api_calls includes that replay, live cost receipt is actual inference authority. Isolated full target batch with other recording rows primary-only; actual identical-config SRT/ASS renders validated for both arms, not full original job integration. Never hand-adjust selection or outputs. A changed proposal/owner/schema/request, invalid response, unverified native/ownership, source drift or unexpected recovery stops. Preserve failure. Any mechanical correction only if positive proof no dispatch/ambiguous resource transition and no frozen case changes; use fresh absent leaf, no new sampling. Long-running task dispatch once, retrieve exact terminal exit. No scoring retry or separate semantic campaign. Central later assesses blinded all-owner delivery, actual costs, protected no-harm and independent evidence; producer only reports mechanical/cost status, promotion_eligible=false. A no-gain or mixed-harm result is legitimate stop evidence.

## Evidence, privacy and handback

Create path-free host-admission.json and host-stop.json under SCRATCH_ROOT. Required fields: exact repo/head/tree/instruction blob, trusted Verify run/job conclusions, actual interpreter/module paths projected relative to candidate, actual harness, owner HEAD/status inventory hash before/after, remote ref/main readback, candidate clean, shortlist/inventory/plan full hashes, actual scope/exclusions/lineage evidence attestations, original/candidate registry hashes and edit inventory, no mutation of prior failure artifacts, producer exits, actual background task IDs, GPU/listener/journal/active-job observations before/after IF Phase B, or explicit not_applicable if no inference. No raw credentials, host media paths or unneeded private environment. If original historical archive path available verify hashes remain unchanged; never modify or clear historical attempt files. Record missing required evidence with reason; no fabricate pass.

Required artifact matrix:
- Input/admission -> inventory, attestations, plan, eligible/rejection receipts, actual preflight checkpoint projections -> SHA-bound retained media/source/MT/review records and current canonical exact replay -> private.
- Matched execution -> actual per-arm request, visible proposal/response, native intent/terminal, start/done hash-bound log projections, runtime/cost/lifecycle, selected/replay/checkpoint projections -> exact source and actual wire, one comparison, release/auth -> private; raw token sequences, hidden thought, full checkpoints stay local, no raw-hash reconstruction claim from projections.
- Delivery -> actual SRT/ASS bytes and lineage inventory, selected projection, blind/unblind/result/stop -> owner/text/timing conservation and actual cost ratios; independent assessment pending -> private.
- Host -> admission and stop receipts and actual producer status, frozen remote/registry/retained input identities, resource readback -> host-attested; no new inference on defer.
- All partial evidence -> retain original scratch and logs, include available screened projections, explicitly identify unavailable/missing named criterion -> private.

Use staged exporter, no ad hoc raw trace copying. It projects private source/dialogue necessary for adjudication and actual visible requests/subtitle files; raw checkpoints/native generated token arrays/reasoning/config/registry/credentials/model/media/host/Hindsight logs remain local. Review all projected evidence locally for secrets and private paths; do not print actual keys. If a required artifact cannot safely be shared, preserve it, record original size/hash and explicit omission; no source edits or reruns. The collect/pack commands are:

    "$STUDIO_PY" scripts/context_enrichment_export.py collect --scratch "$SCRATCH_ROOT" --output "$SCRATCH_ROOT/share"
    ARCHIVE="$SCRATCH_ROOT/issue86-context-enrichment-evidence.tar.gz"
    "$STUDIO_PY" scripts/context_enrichment_export.py pack --root "$SCRATCH_ROOT/share" --archive "$ARCHIVE"

Require exporter actual rc0, complete expected manifest, no duplicate/traversing/extraneous members, actual external digest/size. Inspect share files before pack. If exporter fails, preserve original files, record failure and safe available evidence; do not alter producer or re-execute. Private archive delivery in Central chat (operator may attach), never publish to GitHub. If no plan due preflight failure, include host stop + available inventory; report missing plan and log commitment. Keep scratch and WT until Central adjudication.

Return STATUS=DEFER_NO_DISCRIMINATING_INPUT | COMPLETE_FOR_CENTRAL_REVIEW | BLOCKED | FAIL | STALE; EXACT_HEAD_VERIFY; PREFLIGHT_ELIGIBLE/SCANNED/SELECTED/FAMILIES; ACTUAL_NATIVE_DISPATCHES/SETTLED/UNKNOWN/RESERVATIONS; AUTHENTICATION/RELEASE; cost ratios if completed; actual delivery proof; independence/exposure limitation; archive SHA/size/path and missing required evidence. No further work after delivery.

Canonical friction block, even if no events:

    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"

Nonempty events: scenario, requested_shape, effective_shape, rewrite_provenance (none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown), event_kind (pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other), execution_effect (not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown), correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate. Record actual harness and supported task execution. Distinguish source/qualification failure from command friction. Central owns independent assessment and any later production implementation.

# #104 residual continuation — Central correction

Original source 5327eccb89b2898839b24cd26322e100932b0f73, evidence direct child 6f8cc870dd732e9ec0b4f6f9d488b2728f8a9ccb. Original plan e95cc391c41f124ec50d6c6df37b7df6fae1eb09fe893b00d9b68eefbba7827d consumed once, blocked post-review at B01-treatment render. Preserve all originals. Do not run original qualify_issue104.py prepare/run. No new specialist batch, B01 inference, ASR, visual acquisition, assessment or case substitution. User's existing conditional budget authorization covers only the unexecuted remainder after successful corrective preflight. No production source change or PR. Exact B/D and accepted main remain fixed.

## Central-authored correction
The first corrective preflight (source 11db48e92b6192e3e2533a4564d4cc6985b09930) passed 45 CPU tests but stopped before plan creation: original candidate had advanced to the authorized evidence-only child. Admit that exact clean child at tree ceb96c97549b2a4dae10f8e04beb7527a35ab2a1 only, with single execution parent, original execution tree, exact six regular added evidence blobs and unchanged producer SHA256; reject all other heads, source deltas, modes and dirty states. Keep historical execution identity in original plan and separately record prior checkout identity in continuation plan. No reset or changes to original worktree; no original plan rerun. Prior failed corrective prepare consumed zero inference and no continuation marker; preserve its scratch. New corrective preflight requires the real Git-object regression checks in addition to existing gates.

Qualification helper now binds the original admitted embedded receipt, observed container identity, authored-native-shaped owner scope and actual review-group digest before canonical rendering. No validator or source/meaning authority relaxed. Original fixed inputs, keys, prompts, response schema, selector, runtime, controls and ordering unchanged. All 38 admitted arms must pass CPU actual dual-format rendering with fixture replies; recheck all original static capture wires and D transformation; recover B01 treatment by feeding its two exact already-settled raw replies to canonical application offline, verify canonical and dispatched request hashes, correlated raw response hash, matching review fields, actual delivered SRT/ASS. No new inference in preflight. B01 generation already showed no incremental gain. Do not tune it. D06 remains unavailable. C remains deferred. Editorial and B01-control outcomes retained, not repeated.

## Host commands
Owner /workspace/nvidia-transcribe. Prior private root /workspace/nemovox-104-final.EitMU04h. Do not modify original candidate, B/D worktrees, run, preflight or evidence. New private root with fresh corrected detached checkout; reuse original B/D exact clean worktrees after identity checks. Verify actual owner/remote status, fetch issue/104 exact staged head before worktree, preserve accepted main and #110/#111 refs. Set STAGED_SHA from kickoff. Use existing interpreter, no installs.
    umask 077
    OWNER=/workspace/nvidia-transcribe
    PRIOR=/workspace/nemovox-104-final.EitMU04h
    SCRATCH_ROOT=$(mktemp -d /workspace/nemovox-104-cont.XXXXXXXX)
    git -C "$OWNER" fetch origin refs/heads/issue/104
    test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$STAGED_SHA"
    git -C "$OWNER" worktree add --detach "$SCRATCH_ROOT/candidate" "$STAGED_SHA"
    PY="$OWNER/.venv-studio/bin/python"
    test -x "$PY" || PY="$OWNER/.venv/bin/python"
    cd "$SCRATCH_ROOT/candidate"
    export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
    BENCH="$PWD/.handoff/issue-104/benchmark.json"
    PRODUCER="$PWD/scripts/continue_issue104.py"
    REGISTRY="$NEMOVOX_MODEL_RESOURCES"
    test -n "$REGISTRY" || REGISTRY="$OWNER/configs/model-resources.local.json"
    REGISTRY=$(realpath -e -- "$REGISTRY")
    "$PY" -c 'from pathlib import Path; import scripts.continue_issue104 as c; import nvidia_transcribe.translation_review as t; r=Path.cwd(); assert Path(c.__file__).resolve().is_relative_to(r/"scripts"); assert Path(t.__file__).resolve().is_relative_to(r/"src"); [compile(p.read_bytes(),str(p),"exec") for p in (r/"scripts/qualify_issue104.py",r/"scripts/continue_issue104.py",r/"tests/test_issue104_continuation.py")]'
    "$PY" -m pytest -q -m "not gpu" tests/test_issue104_mechanism_campaign.py tests/test_issue104_continuation.py
    nvidia-smi
    "$PY" "$PRODUCER" prepare --commit "$STAGED_SHA" --b-root "$PRIOR/b" --d-root "$PRIOR/d" --prior-root "$PRIOR" --benchmark "$BENCH" --registry "$REGISTRY" --output "$SCRATCH_ROOT/preflight"
    PLAN="$SCRATCH_ROOT/preflight/plan.json"
    PLAN_SHA=$(sha256sum "$PLAN" | cut -d ' ' -f 1)
Inspect actual exits, prior evidence checkout/tree and exact delta, 38 CPU arms, recovered B01 outcome, receipt and immutable original commitments. Prepare must be zero native. Verify effective registry, exact runtime, original attempt settlement, lifecycle release, new source and preserved remote refs, all cost gates. No new model spend if preflight fails; no source remediation by agent. Original elapsed approx 111s; conservatively charge 180s, not claimed as measured. Remaining: <=66 text attempts (70 aggregate planned, 4 already spent), 0 MT, 587144 charged work, 3510.6021772419917 native wall seconds, 5220s elapsed, 3149818 cumulative reservation headroom; original 600000/3600/5400/3260416 ceilings unchanged. No new approval within these same frozen boundaries. No duplicate case or prior request. Execute once only if every applicable condition passes:
    "$PY" "$PRODUCER" run --commit "$STAGED_SHA" --b-root "$PRIOR/b" --d-root "$PRIOR/d" --prior-root "$PRIOR" --benchmark "$BENCH" --registry "$REGISTRY" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output "$SCRATCH_ROOT/run" --confirm-live
The continuation writes a separate exclusive consumption marker at prior root; never overwrite original plan/ledger/outputs. B02–B04 first, then D01–D05, A01–A04 and E01–E06 with the four original A probes. Preserve original 4 attempts and 4 MT rows in cumulative ledger, new session identities distinct, no new MT. On failure preserve original and new evidence, no repeat. Resource conflict no eviction; normal owned cleanup. No key retrieval/local grading.

## Evidence and acceptance
Required:
- Exact source/tree/changed paths, actual import/compile/test/prepare/run exits; sanitized CPU arm inventory and receipt, original source/plan/archive/ledger/registry and preserved ref commitments; actual zero native work preflight.
- B01 recovered outcome, recovery.json, raw-original/replayed report hashes, exact intent/terminal identities and matched report fields; actual SRT/ASS physical snapshot with zero new native attempts. Original failure preserved.
- Residual run summary and actual cumulative ledger, separate new attempt counts/cost vs retained cost; all actual dispositions (including missing/unavailable and original failures), actual native terminal/intent receipts and release evidence; registry/owner/ref preservation and no new MT/ASR/visual/grading.
- Public sanitized evidence-only child of corrected staged head at .handoff/issue-104/evidence/continuation/{admission.json,preflight.json,summary.json,preservation.json,friction.yaml,manifest.json}; manifest SHA256/bytes of five payloads and private archive commitment. No overwrite of prior final evidence. No new PR. Original raw replies and original private archive stay private; new run/private-evidence.tar.gz from producer, <=8MiB projected payloads, safe member inventory and all SHA256/bytes verified. Include recovered outcome and recovery.json; no raw hidden reasoning. Screen any unexpected host-sensitive data before private upload, preserve originals and hashes, report screening. If preflight blocked, return actual decisive evidence; do not manufacture run summary or archive. Attach only new bounded archive if produced; Central already has original. No local grade. Stop after handback.
- COMMAND_SHAPE_FRICTION canonical fields, record any actual command correction. No KB friction inferred from Central implementation defect.

No merge, promotion, deployment, closure or assessment authorization. This repair is solely to complete the original bounded experiment.

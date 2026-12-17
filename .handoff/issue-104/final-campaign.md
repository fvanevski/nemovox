# Final consolidated mechanism campaign — issue #104

## Authority and scope
Operator authorization 2026-12-16: prepare this campaign and admit numerical inference only after completed design and cost preflight. Preserve main 40b305b51c8b5fbac7102e677ebcb83995ee3bd1, #110 at 4b8d54562e829c0f3c370187424cad663672da4a, #111 at 7b6a3ca1764e8da2bbe1bd1a8a604437d6b36be9. Research-only. No promotion, source edits by local agent, new PR, deployment, issue closure, natural-gate relaxation, external service interruption, implicit model download, ASR or visual acquisition. All original source/evidence branches and negative results preserved.

Frozen benchmark: .handoff/issue-104/benchmark.json. Central-only key commitment SHA256 b623cb26b4a931e37f7c82a2f8321165ab3d64933a57c788455c9206536862f0. Never obtain or transmit keys to local agent/model. Twenty original authored scenarios; no sampled natural material or actual audio recognition truth. Authored inputs are not native recognition or specialist MT receipts. CPU captures and fixed D/E initial alternatives are not model responses. Native replies only count after actual invocation/settlement. No model grading.

## Contrasts and prospective interpretation
A01-A02: useful same-account earlier evidence; A03-A04: contrary or unrelated earlier context. Control gets evidence at comparison, treatment additionally at proposal; exact owned context plus guidance. Four generation-only probes (hint and corrected-source oracle on A01/A02), not additional selection arms. Test H6/H10 versus ordinary source sufficiency. Oracle intentionally changes source, is not a production intervention.
B01-B02: aligned useful embedded evidence; B03 wrong-edition contradiction; B04 off-time cue. Both arms on exact B worktree; control wire must equal main capture. Actual embedded projection/authority, not hand-injected B evidence. Separate four-cue editorial-led fixture: actual silent-media extraction, selected specialist generation and SRT/ASS, explicit editorial authority, no speaker invention, no ASR. Measure actual costs and absence of ASR, not counterfactual speedup or audio superiority.
D01-D06: connected condition, joint agency, harmful condition reversal, uncertainty with separate material repair, equivalence, measured physical control. Actual #111 instruction transformation in exact D worktree applied to identical canonical control wire. Fixed alternatives. No production D checkpoint claim. Distinguish H11 elicitation from H8 status-transition representation. Unchanged reducer and deterministic transition test; no relaxed veto. D06 unavailable prospectively if no protected gain in actual geometry.
E01-E06: precise correction, unrelated lyric, erroneous initial relationship, ambiguity, harmful initial interpretation, connected conditional. Fixed admitted initial and authored observation identical both arms, one supplemental instruction addition; actual native supplement and downstream decision. Test H7 preservation versus necessary correction. No frames invented, no acquisition claim, no retention-set revival.
C/H12 deferred: no independently verified spoken specimens. Do not use silent media, authored source text or TTS text as acoustic ground truth. Preserve C1 and previous deferral.

Central grades only after handback against frozen keys. For each case assess stage-specific material propositions, actual generation, active alternative, selected English and actual SRT/ASS; distinguish uncertain, deficient, and harmful. No exact-string scoring. A/E are mechanism prototypes, not production admission changes. Per mechanism screening: at least two materially improved complete allocations from distinct authored scenarios and zero introduced consequential losses across protected controls; missing/invalid/unknown not a pass. B editorial functional screen: all four cue propositions preserved, exact authority, no ASR, full delivery and specialist receipt reconciliation. No synthetic success retroactively passes natural gates. This is a small controlled screen, not a population error-rate estimate. Central authored and counter-reviewed keys, no separate independent assessor yet.

## Numerical gates
72 text attempts maximum (40 primary, up to 28 downstream, four probes); 8 specialist row attempts across up to 2 batches (four primary plus one objective fallback). 600000 charged work ceiling, including actual uncached prompt+output, specialist input+output and conservatively reserved unknown/inflight. Per text body <=32768 bytes, completion cap 4096, native reservation bytes+8192+4096 <=45056. Aggregate reservation ceiling 3260416, not actual work estimate. Context capacity must accommodate maximum reservation. Before each dispatch require remaining full reservation and wall budget. Native wall 3600s, elapsed 5400s, request timeout 90s, specialist wait 300s with normal cleanup and batch wall reservation 600s. Overrun or uncertain native terminal stops further work, retain actual cost and unknown reservations; no retry/replay or expanded budget. Timeout is not a hard guarantee on OS/cleanup wall. Plan inventory fixed before outcomes. B editorial then B supplemental; D/A/E in fixed order, alternating matched arm order by case ID. B preflight failure excludes affected scope explicitly, not other admitted components. No outcome-based pruning, substitution or replenishment. If budget exhausted, stop and record unexecuted cases. One-shot exclusive plan consumption marker. Internal child modes not standalone live commands.

## Host execution
From actual owner checkout /workspace/nvidia-transcribe, verify origin, status and all protected refs; fetch exact refs and verify staged identity. Create private scratch and detached worktrees without changing owner checkout. Use existing interpreter; no installs. Set STAGED_SHA from kickoff.
    umask 077
    SCRATCH_ROOT=$(mktemp -d /workspace/nemovox-104-final.XXXXXXXX)
    git worktree add --detach "$SCRATCH_ROOT/candidate" "$STAGED_SHA"
    git worktree add --detach "$SCRATCH_ROOT/b" 4b8d54562e829c0f3c370187424cad663672da4a
    git worktree add --detach "$SCRATCH_ROOT/d" 7b6a3ca1764e8da2bbe1bd1a8a604437d6b36be9
    PY=/workspace/nvidia-transcribe/.venv-studio/bin/python
    test -x "$PY" || PY=/workspace/nvidia-transcribe/.venv/bin/python
    cd "$SCRATCH_ROOT/candidate"
    export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1
    BENCH="$PWD/.handoff/issue-104/benchmark.json"
    PRODUCER="$PWD/scripts/qualify_issue104.py"
    "$PY" -c 'from pathlib import Path; import nvidia_transcribe.translation_review as t; import scripts.qualify_issue104 as q; r=Path.cwd(); assert Path(t.__file__).resolve().is_relative_to(r/"src"); assert Path(q.__file__).resolve().is_relative_to(r/"scripts")'
    "$PY" -c 'from pathlib import Path; p=Path("scripts/qualify_issue104.py"); compile(p.read_bytes(),str(p),"exec")'
    "$PY" -m pytest -q -m "not gpu" tests/test_issue104_mechanism_campaign.py
Resolve effective existing registry (environment setting or owner config); don't modify it.
    REGISTRY="$NEMOVOX_MODEL_RESOURCES"
    test -n "$REGISTRY" || REGISTRY=/workspace/nvidia-transcribe/configs/model-resources.local.json
    REGISTRY=$(realpath -e -- "$REGISTRY")
    nvidia-smi
    "$PY" "$PRODUCER" prepare --commit "$STAGED_SHA" --b-root "$SCRATCH_ROOT/b" --d-root "$SCRATCH_ROOT/d" --benchmark "$BENCH" --registry "$REGISTRY" --output "$SCRATCH_ROOT/preflight"
    PLAN="$SCRATCH_ROOT/preflight/plan.json"
    PLAN_SHA=$(sha256sum "$PLAN" | cut -d ' ' -f 1)
Inspect actual tests, plan, source identities, runtime/registry, declared context, static wire inventory, dynamic reservation, cost ceilings, unavailable scope and service ownership. No native requests in preparation. Validate preserved remote refs immediately before live. All admitted gates must pass; no additional approval needed within stated operator conditional authorization. If unrelated process occupies resources, fail closed; never evict. Do not run if tests/preparation fail. 
    "$PY" "$PRODUCER" run --commit "$STAGED_SHA" --b-root "$SCRATCH_ROOT/b" --d-root "$SCRATCH_ROOT/d" --benchmark "$BENCH" --registry "$REGISTRY" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output "$SCRATCH_ROOT/run" --confirm-live
Record actual exit, no rerun of consumed plan, no hidden recovery. Normal owned resource cleanup allowed/required. Preserve failure receipts. Routine shell/path remediation only; substantive defects escalate to Central.

## Handback
Public evidence-only commit on issue/104, exact parent, nonforce: .handoff/issue-104/evidence/final/{admission.json,preflight.json,summary.json,preservation.json,friction.yaml,manifest.json}. Include actual exits, source/producer/benchmark/keys commitments, actual plan SHA and static/dynamic numerical admission, runtime identity (not private paths), per-case/arm status, actual known/unknown/inflight work, actual elapsed/wall and lifecycle, refs/registry/owner preservation, source/ASR/visual counts. If preflight blocked, preserve actual evidence and absent scope, no invented outcome. Manifest authenticates all five payloads and private archive digest/bytes/manifest. No raw wires, model outputs, private paths, keys or hidden reasoning in public. Private archive from run/private-evidence.tar.gz <=8MiB uncompressed projected payloads; verify safe member inventory and SHA256/bytes. Attach to Central privately; screen only sensitive data, preserve original commitment and explain screening. Include native intents/terminal/unknown receipt projections, actual synthetic selected/rendered output, actual release receipts. If export blocked, preserve originals and report exact blocker; no repeat inference. No local semantic grading. Central decides final dispositions. Stop at handback.

COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"

If nonempty, record requested/effective invocation, provenance, failure/effect, correction, replacement, recipe/resource, contract conflict and durable gap. Redact sensitive values.

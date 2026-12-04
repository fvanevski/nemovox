# Issue #59 Campaign 3 — finish outstanding specialist arms and isolate startup cost

Central-owned implementation, local Build executes. C2 authenticated: 85 focused/658 full CPU passes; four artifacts content-verified; Hy failed in CUDA graph dynamic RoPE initialization before generation; MetricX admission was malformed by Central, no inference; PLaMo 24/24 cold default complete. Do not repeat acquisition, C1 controls or C2 PLaMo semantic campaign. This release authorizes 36 MetricX first executions, 24 Hy graph-free new configuration, 24 PLaMo graph-free operational observations. One isolated stage per arm, new journals, no failed replay or tuning. PLaMo repeat is an operational comparison with exact C2 inputs/outputs, not additional independent semantic specimens. No install, download, global config/service change, natural inference, holdout, PR or remote mutation.

## Admission and continuity

Owner /workspace/nvidia-transcribe. Fetch refs/heads/issue/59 before local object proof, read refs for issue/59, issue/58, main, issue/56; exact kickoff SHA/tree/handoff and protected main 9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc, #58 dba063cb9591e093145cd2b5dbb3c7411e71f9da, #56 97b4ce9920cb810893b829a297fa81f89ed5b328. Preserve owner checkout. New scratch on /workspace: umask 077; mktemp -d /workspace/nemovox-issue59-c3.XXXXXXXX; chmod 700; git worktree add --detach "$scratch/candidate" <kickoff SHA>; mkdir -m 700 "$scratch/evidence" "$scratch/inputs" "$scratch/metricx-bf16" "$scratch/hy-mt3-fp8" "$scratch/plamo-nvfp4". Actual role and interpreter/import proof. Authenticate C2 archive /workspace/nemovox-issue59-c2.t67hvzER/nemovox-issue59-c2-private-evidence.tar.gz sha ca9716dab29cfdf4220f24150a0ba8089e5454155c9d873aa220397b717194a4 and C1 archive/metadata exact C2 contract; verify internal checksums, safe regular relative unique members. Copy prior exact candidate_metadata.json to "$scratch/inputs/candidate_metadata.json" mode0600. If archive unavailable use retained exact metadata member and record continuity limitation; no search campaign. Preserve prior journals and acquired roots. Runtime reauthenticates selected artifact contents, not a new inventory/acquisition. PLaMo prior license/code audit remains evidence only for identical bytes; check exact manifest; prior publisher SHA256 modeling_plamo.py 498ff5f52b565315325ffff29b6c5e628a55156a4df5cd2bacb48a9c8697f32b; tokenization_plamo.py 68b769d516541603857ce9d2813e48193efe41abb64c1091311b973d491724d9.

## Exact release without hand-transcribed plan hashes

Operator kickoff specifies immutable release comment ID and canonical SHA256 of its JSON body. Retrieve that exact comment via read-only authenticated GitHub API, not a generated local plan:
gh api repos/fvanevski/nemovox/issues/comments/<kickoff-comment-id> --jq .body > "$scratch/inputs/release.json"
chmod 600 "$scratch/inputs/release.json"
Use supplied release_sha verbatim. The CLI checks canonical digest, exact head, merged completion contract, all three plan and admission digests and work counts before any prepare/run/export. No locally generated approval, no hand-correction of digests, no alternative comment. A malformed or modified release stops live admission; return precise diagnostics. Public release only contains synthetic plan identities, no private data. Operator delivering kickoff is execution authority.

## Deterministic validation

Candidate cwd, py=/workspace/nvidia-transcribe/.venv/bin/python; export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1. Verify package imports candidate, exact interpreter/package versions as C2. 
"$py" -m pytest -q -m 'not gpu' tests/test_capability_specialist_campaign.py tests/test_capability_development.py tests/test_capability_eval.py tests/test_capability_inventory.py tests/test_model_resources.py
"$py" -m pytest -q -m 'not gpu'
"$py" -m scripts.capability_specialist_campaign --help
"$py" -m scripts.capability_specialist_worker --help
git diff --check
Return raw logs and actual counts. Regressions check all-arm release binding, 60-character digest rejection, stale head, missing arm, wrong full digest, admitted eager kwargs/unchanged precision and PLaMo code opt-in. No local semantic or test edits. Resolve ordinary permissions/import environment/caches/command invocation operationally. Exact head failure blocks live; unaffected continuity/corpus metadata can proceed.

## Live: one stage per arm, sequential MetricX, Hy, PLaMo

Use fresh private caches and shared ModelLifecycle worker lease, quiescent SM120, no owner job, protected Studio active idle permitted, free VRAM thresholds in code. No external service eviction. Use exact existing interpreter/versions, same paths, 20 GiB workspace reserve plus 2 GiB margin for scratch; check before/after. No dependency install/upgrade or new assets. For each arm:
"$py" -m scripts.capability_specialist_campaign prepare --arm "$arm" --root "$scratch/$arm" --release "$scratch/inputs/release.json" --release-sha "$release_sha"
"$py" -m scripts.capability_specialist_campaign run --arm "$arm" --root "$scratch/$arm" --release "$scratch/inputs/release.json" --release-sha "$release_sha" --metadata "$scratch/inputs/candidate_metadata.json" --live
For PLaMo only append --allow-plamo-publisher-code after exact same previously accepted bytes/permission confirmed. Export if journal exists:
"$py" -m scripts.capability_specialist_campaign export --arm "$arm" --root "$scratch/$arm" --release "$scratch/inputs/release.json" --release-sha "$release_sha" --output "$scratch/evidence/results-$arm.json"
MetricX unchanged safe weights-only MT5 regression, 36 exact hypotheses, record actual raw/clipped scores, token IDs digest/EOS checks, dtype/device and model load diagnostics. No thresholds or selector decisions. If loader/runtime fails, preserve diagnostics, no unsafe deserialization or alternative architecture. Hy explicit enforce_eager=True from plan, same FP8 and settings; verify actual graph/compile disabled, native architecture/kernel, no CPU fallback. PLaMo exact same eager intervention, same 24 authored requests as C2; compare cold init/load/infer/wall/release, native kernel/VRAM, outputs and finish reasons to C2 cold default. Do not assume byte equality means correctness or require it as a test. No warm-cache experiment, no repeated timing run; Central adjudicates tradeoff and semantic drift. Eager disables both compilation and CUDA graphs; this is a bundled execution-mode intervention, not isolated graph-only performance attribution. For each arm sample GPU process/device peak at 1s as before, actual sample counts, startup/load/JIT/graph, wall, input/output/cache, unknown explicitly. Keep worker logs privately, sanitized bounded engine diagnostics. If an arm fails, prove group exited/VRAM restored before next independent arm; stop all live if release cannot be verified. Do not retry terminal work or locally alter flags/prompt/settings. Preserve old C2 Hy failure; new configuration is not replay. Do not rerun PLaMo cold baseline.

## Corpus readiness (no download)

Read ISSUE_59_C3_CORPUS.md. Central identified MSLT v1.0 and v1.1 as concrete natural conversation route; no further source landscape survey or repeated Studio inventory. If operator has new independent reviewer availability or cleared material, return only that new evidence. No dataset download, login, accepting terms, source/label materialization or inference; no #56 recovery. Central obtains separate corpus acquisition/authority release; unresolved natural qualification remains explicit and does not block authored work.

## Return once

Private tar.gz mode0600 with complete SHA256SUMS, safe regular relative members, no links/duplicates, path size SHA256. E1 exact source/head/import/CPU raw logs + release identity and checks; E2 MetricX 36 states/scores and safe-loader diagnostics; E3 Hy 24 states/native eager recovery; E4 PLaMo 24 states and cold-to-cold operational comparison with C2 evidence (not new independent semantic support); E5 exact prior artifact/runtime/receipt continuity and lifecycle/telemetry, before/after protected refs/services/owner; E6 new corpus authority evidence only or no change, remaining blockers. PASS/PARTIAL/FAIL/BLOCKED/NOT_EVALUATED, actual evidence not inferred; note Central admission defect resolved or not. No raw journals/plans/native responses/reasoning/token arrays/private media/config/credentials/weights. Authored normalized outputs only. Preserve scratch and original C2 evidence. No GitHub upload or write. Stop after independently admitted arms and evidence completed or material blocker. No semantic local correction. 
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
Event fields scenario, requested_shape, effective_shape, rewrite_provenance, event_kind, execution_effect, correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate. Native OpenCode tools first; Serena targeted symbols/diagnostics, GitNexus read-only graph if useful, Probe supplemental, RTK raw passthrough for exact evidence as live harness requires, OpenViking bounded durable context only. No independent local PR review. Central owns substantive code and semantic adjudication.

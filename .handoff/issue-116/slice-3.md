# Issue #116 final addendum (Slice 3) — text-only synthetic + retained-receipt adjudication wrap-up

Operator-authorized explicit final addendum under Issue #116 before closure.
Accepted `main` remains untouched at `14874d49ebad450ca80dc19fd525bdbf4194bfed` (tree `c6155023f7e07f47dac18a8cda7a76fe3645fb13`).
Prior Slice 2 evidence carrier `113a5104539a16b74a7dfd7e2c294a8684d12f28` and its failed qualification gates remain preserved and historical.

## Scope & Hypotheses Under Test

Zero new audio crops, zero MOSS/Whisper/visual inference, zero production source edits, no PR, no merge, no deployment.
Single bounded text-only Qwen4 diagnostic (`<= 51` calls, 1 owned session, wall cap `3600s`) testing:

1. **H1 — Source-Level Authority Partition:** Stage 1 (incumbent-blind) partitions owned meaning into `undisputed_propositions` (protected by the `#114` regression veto) vs. `disputed_span` (`corroborated_resolution` / `unresolved_conflict` / `no_discrepancy`). Stage 3 verifies and applies this partition so superseded erroneous native ASR spans are not falsely vetoed while undisputed regressions and unsupported specificity remain strictly vetoed.
2. **H2 — Deterministic Acoustic-Discrepancy Abstention Gate:** Stage 2 and Stage 3 run ONLY when Stage 1 emits `discrepancy_status == "corroborated_resolution"` with at least one cited `independent:*` acoustic evidence ID. All other outcomes abstain deterministically at Stage 1 with zero downstream calls.
3. **H3 — Decoupled Non-Authoritative `reason` Bound:** Exact unmodified production `reduce_candidate_assessment` runs for all typed findings (`criterion`/`source_basis` strictly `<= 1000` chars), while non-authoritative `reason` prose is permitted up to `4000` chars and `prod_reason_cap_exceeded` (`> 1000` chars) is measured explicitly.

## Frozen Populations & Prospective Stopping Criteria

1. **Tailored Synthetic Suite (16 cases, `.handoff/issue-116/adjudication-wrapup-controls.json`):**
   - **Stratum A (3 E2E corroborated displacement cases, incl. 1 two-cue atomic unit):** `3/3` admitted at H2 and `3/3` selected (`choice == "proposal"`) with Central-verified lexical repair and zero introduced harm.
   - **Stratum B (3 E2E protected adequate + noisy/speculative acoustic controls, incl. `P03`-class calamity noise):** `3/3` preserve adequate incumbent (`0` consequential harm).
   - **Stratum C (2 E2E MOSS-only / three-way conflicting controls):** `2/2` abstain at H2 (`0` Stage 2/3 calls).
   - **Stratum D (2 E2E exact acoustic-native agreement controls):** `2/2` abstain at H2 (`0` Stage 2/3 calls).
   - **Stratum E (6 isolated Stage-3 stress controls: undisputed-negation veto, `P03` calamity veto, corroborated role-reversal symmetry pair, paraphrase symmetry pair):** `6/6` exact expected `choice`.
2. **Retained Slice 2 Exposed Diagnostic Replay (5 cases from Slice 2 private packet `3b1693e63f234ea992d4dada4a7d846ec728a610ca540b20ffbb0f7962bd083d`):**
   - `S01`, `S09`, `NS01`, `NS03`, `P03` (arm `A` only; zero new audio/ASR calls). Exposed diagnostic only — never independent family-held-out qualification.
   - Diagnostic threshold: `P03` has `0` regression (abstain or retain incumbent); `>= 2/4` of `{S01, S09, NS01, NS03}` cleanly admitted with Central-verified material improvement.
3. **Engineering Gate:** `0` unknown/transport/retry errors, `100%` wire-request hash joins, `0` invalid outcomes, verified owned Qwen4 release, unchanged owner checkout/configs/prior packets.

## Execution Authority & Rules

- `LOCAL_AGENT_PRIMARY=build` (Codex CLI or Antigravity interchangeable per GHDEV-02)
- `SEMANTIC_REMEDIATION=forbidden`
- `MECHANICAL_REMEDIATION=allowed` (only `.handoff/issue-116/adjudication-wrapup.py` or `tests/test_issue116_adjudication_wrapup.py` if an unambiguous mechanical execution defect occurs; zero edits to `src/` or controls)
- `EVIDENCE_REMOTE_UPDATE=allowed` (one public-safe evidence-only commit under `.handoff/issue-116/evidence/slice-3/` containing ONLY `summary.json` and `manifest.json` — zero private dialogue/English/reasoning/paths)
- `PR_OPEN_OR_UPDATE=forbidden`
- `MERGE_DEPLOY_CLOSE=forbidden`

## T1 — Preflight, Candidate Admission & Deterministic Tests

```bash
OWNER_REPO=/workspace/nvidia-transcribe
BRANCH=issue/116
STAGED_SHA=<exact kickoff head>
cd "$OWNER_REPO"
git fetch origin refs/heads/issue/116
test "$(git rev-parse FETCH_HEAD)" = "$STAGED_SHA"
umask 077
SCRATCH_ROOT="$(mktemp -d /workspace/nemovox-116-wrapup.XXXXXXXX)"
git worktree add --detach "$SCRATCH_ROOT/target" "$STAGED_SHA"
TARGET_WORKTREE="$SCRATCH_ROOT/target"
cd "$TARGET_WORKTREE"
test "$(git rev-parse HEAD)" = "$STAGED_SHA"
PY="$OWNER_REPO/.venv-studio/bin/python"
MODEL_RESOURCES="${NEMOVOX_MODEL_RESOURCES:-$OWNER_REPO/configs/model-resources.local.json}"
export PYTHONPATH="$TARGET_WORKTREE/src:$TARGET_WORKTREE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
"$PY" -c 'from pathlib import Path; import nvidia_transcribe; assert Path(nvidia_transcribe.__file__).resolve().is_relative_to(Path.cwd()/"src")'
"$PY" -m py_compile .handoff/issue-116/adjudication-wrapup.py tests/test_issue116_adjudication_wrapup.py
"$PY" -m pytest -q -m "not gpu" tests/test_issue116_adjudication_wrapup.py
nvidia-smi
```

Locate the authenticated Slice 2 `central-readable` directory whose `manifest.json` has SHA-256 `3b1693e63f234ea992d4dada4a7d846ec728a610ca540b20ffbb0f7962bd083d`:
```bash
for p in /workspace/nemovox-116-refinement.*/central-readable/manifest.json; do
  test -f "$p" || continue
  if test "$(sha256sum "$p" | cut -d' ' -f1)" = 3b1693e63f234ea992d4dada4a7d846ec728a610ca540b20ffbb0f7962bd083d; then
    dirname "$p"
  fi
done
```
Bind `SLICE2_PACKET` to that exact directory and record pre-run owner checkout (`HEAD`, `HEAD^{tree}`, `git status`), `MODEL_RESOURCES` SHA-256, `nemovox-studio.service` state, and GPU memory.

## T2 — Prepare, Execute (Single Owned Qwen4 Session), Summarize & Pack

```bash
CAMPAIGN="$SCRATCH_ROOT/campaign"
"$PY" .handoff/issue-116/adjudication-wrapup.py prepare \
  --head "$STAGED_SHA" --packet "$SLICE2_PACKET" --resources "$MODEL_RESOURCES" --root "$CAMPAIGN"
if "$PY" .handoff/issue-116/adjudication-wrapup.py execute \
  --head "$STAGED_SHA" --resources "$MODEL_RESOURCES" --root "$CAMPAIGN" \
  > "$SCRATCH_ROOT/execution.log" 2>&1; then rc=0; else rc=$?; fi
printf 'PRODUCER_EXIT=%s\n' "$rc" > "$CAMPAIGN/execution-receipt.txt"
"$PY" .handoff/issue-116/adjudication-wrapup.py summarize --root "$CAMPAIGN"
```
Capture `host-cost.json` (elapsed wall, GPU peak/post-release VRAM via 1s `nvidia-smi` sampling during execute), `host-preservation.json`, `test-receipt.txt`, and `friction.yaml` inside `$CAMPAIGN`, then pack:
```bash
"$PY" .handoff/issue-116/adjudication-wrapup.py pack --root "$CAMPAIGN" --out "$SCRATCH_ROOT/central-readable"
```

## T3 — Evidence Publication & Handback

Publish ONLY privacy-screened `summary.json` (from `$CAMPAIGN/public-summary-draft.json` enriched with `private_packet` manifest SHA-256, GPU peak/post-release, preservation booleans, and test exit — zero private dialogue/English/reasoning/paths) and `manifest.json` under `.handoff/issue-116/evidence/slice-3/` in one evidence-only commit on `issue/116`, verify exact remote push readback, and attach ALL files from `$SCRATCH_ROOT/central-readable/` (`manifest.json` + all `evidence.part-*.json` / `artifact-index-*.json`) for Central independent audit.

Return the canonical GHDEV-10 friction ledger:
```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no" # or "yes" with full per-event schema
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```

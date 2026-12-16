# Issue 97 Slice 5 — typed physical authority and combined delivery

Central has staged the production implementation, affected consumer changes, tests and a targeted qualification driver. This is host execution and evidence handback, not delegated substantive development. Prior runtime-continuity and protected component evidence remains accepted at its original source. Slice 4 failed integrated promotion and its negative results remain immutable.

## Authority and scope

Use the exact head/tree/instruction blob in the kickoff. Launch directory /workspace/nvidia-transcribe, Antigravity or Codex Build-equivalent (standing interchangeability), or OpenCode Build. Fetch and materialize only the authorized isolated worktree. Mechanical environment, scratch, invocation and packaging recovery is authorized. No source/test/fixture/criterion, registry, model, filesystem or BIOS modifications; no new checkpoint-content hashing, model download/substitution, unrelated GPU/service changes, media acquisition, ASR or MT. Keep owner checkout, deployed settings and previous evidence unchanged. No PR/merge/deployment/closure. One public-safe evidence commit under .handoff/issue-97/evidence/slice-5/ after sealing the private archive; no private dialogue, media, weights, secrets, registry contents or host paths in Git. Stop affected work on substantive failures; preserve actual partial receipts and independent admissible evidence. No retry of unknown native work or favorable-result resampling.

## T1 — exact-head deterministic Verify

Run native Bash from the owner checkout using kickoff variables EXPECTED_HEAD, EXPECTED_TREE, INSTRUCTION_BLOB. Record actual commands, exits, output, versions, initial and final owner HEAD/tracked status. Use literal native commands, no aliases or RTK wrappers.

```bash
set -euo pipefail
umask 077
OWNER=/workspace/nvidia-transcribe
PY="$OWNER/.venv/bin/python"
git -C "$OWNER" fetch --no-tags origin refs/heads/issue/97
test "$(git -C "$OWNER" rev-parse FETCH_HEAD)" = "$EXPECTED_HEAD"
test "$(git -C "$OWNER" rev-parse "$EXPECTED_HEAD^{tree}")" = "$EXPECTED_TREE"
test "$(git -C "$OWNER" rev-parse "$EXPECTED_HEAD:.handoff/issue-97/slice-5.md")" = "$INSTRUCTION_BLOB"
SCRATCH=$(mktemp -d /workspace/nemovox-97-a5.XXXXXXXX)
mkdir -m 700 "$SCRATCH/tmp"
export TMPDIR="$SCRATCH/tmp"
git -C "$OWNER" worktree add --detach "$SCRATCH/worktree" "$EXPECTED_HEAD"
cd "$SCRATCH/worktree"
export PYTHONPATH="$PWD/src:$PWD"
export PATH="/usr/bin:$PATH"
test "$(command -v ffmpeg)" = /usr/bin/ffmpeg
test "$(command -v ffprobe)" = /usr/bin/ffprobe
ffmpeg -version
ffprobe -version
"$PY" -c 'from pathlib import Path; import nvidia_transcribe.physical_authority as a, nvidia_transcribe.review_execution as r, nvidia_transcribe.subtitle_pipeline as s, nvidia_transcribe.studio_review as u, scripts.qualify_issue97_slice5 as q; assert all(Path(m.__file__).resolve().is_relative_to(Path.cwd()) for m in (a,r,s,u,q))'
"$PY" -m compileall -q src scripts tests
git diff --check 3ad948410d042d87423e310bc44c9b76c47388b5 HEAD
"$PY" -m pytest -m "not gpu" -ra
```

The known Slice 4 instruction trailing whitespace has been removed; do not exclude .handoff or report the full-range check green if it fails. The previously qualified FFmpeg PATH fix is already prescribed. Frontend changed only for review projection/inspection; qualify repository-native frontend tests/build in the same disposable worktree:

```bash
(
  cd "$SCRATCH/worktree/web"
  node --version
  npm --version
  npm ci --offline
  npm test
  npm run build
)
```

If the offline lockfile install lacks cached dependencies, ordinary npm ci in this disposable web directory is authorized (lockfile-defined dependencies only, no owner environment edits); preserve the failed log and corrected shape. If the host system PATH does not resolve the qualified existing Node/npm installation, use its existing admitted environment and record actual versions/paths; do not install another global toolchain. No model assets may download. Reuse an authenticated equivalent exact-head trusted backend/frontend receipt if available; retain local import/binary checks. No source/test changes, exclusions or fabricated successes. All required deterministic checks must pass before native work.

## T2 — authenticate retained inputs and prepare once without inference

```bash
PRIOR=/workspace/nemovox-97-a4.WJvrleC2/nemovox-97-slice-4-private-evidence.tar.gz
REGISTRY=${NEMOVOX_MODEL_RESOURCES:-/workspace/nvidia-transcribe/configs/model-resources.local.json}
test "$(sha256sum "$PRIOR" | cut -d' ' -f1)" = 9654d756abb3f38eb44058a20f41433456d33e5ce64a5553c0d3d5928b5cc70b
test "$(sha256sum "$REGISTRY" | cut -d' ' -f1)" = 16ed15f793c44070459ba8bd9afa07fd5ca0cfba49115585d8e268b7642eff30
"$PY" -m scripts.qualify_issue97_slice5 prepare --root "$PWD" --commit "$EXPECTED_HEAD" --registry "$REGISTRY" --archive "$PRIOR" --output "$SCRATCH/plan"
PLAN="$SCRATCH/plan/plan.json"
PLAN_SHA=$(sha256sum "$PLAN" | cut -d' ' -f1)
```

If prior archive moved, locate only identical archive by the above digest, no regeneration. Authenticates 98 payloads, manifest 25f244bd453370041533a5b32832565bab029af366a7564b408bf60303e5f1b5 and plan 2999a1fbc6acf605ebee95b5447d0830d315a39a035ff76e6a4e87e575aa5d50 at actual Slice 4 producer. Preserves exact exposed authored compact-pack fixed alternatives and exact actual realized compact-pack comparator wire including prior P3 failed geometry. Offline controls use historical responses with explicitly synthetic typed fields solely to test deterministic authority; never count them as actual native v7 responses. P1/P2 protected gain must remain eligible and P3 model-origin physical claim must not bypass failed evidence. Historical F01 remains an unresolved read-only regression diagnostic, not new native evidence. Retain offline-controls.json. Plan binds exact alternatives/controls, one compact-pack cohort, plain/measured arms and current installation continuity. Check runtime observation admitted, two equal observations, changed_components=[], ninfer_qwen4_installation/v4, checkpoint content_verification=not_performed and no checkpoint sha256. Stop if required input/offline authority controls fail; do not edit source or replace fixtures.

## T3 — natural status

NOT_AVAILABLE. No acquisition or new natural-family claim. Exposed cases are targeted regression evidence.

## T4 — bounded prospective native work

Only after T1/T2 pass:

```bash
"$PY" -m scripts.qualify_issue97_slice5 run --root "$PWD" --commit "$EXPECTED_HEAD" --registry "$REGISTRY" --archive "$PRIOR" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output "$SCRATCH/run" --confirm-live
```

Two fixed matched pairs (4 calls), one plain/measured compact-pack realization (nominal 4 calls); nominal 8 total. Existing hard bounds: 24 matched, 12 realization, 600000 known work tokens, 5400 s total, 180 s per native request, one owned client at a time. Preserve existing bounded canonical recovery; no unknown attempt replay, no runtime drift retry, no release/ownership bypass. No additional inference, resampling or natural selection. New typed assessment must actually be returned by native model; a valid schema alone is not effectiveness. Complete realization uses ordinary review, final reconciliation and canonical delivery, not manual mechanism orchestration. Completed same-identity continuation requires exact selected rows, unchanged checkpoint, zero calls and zero additional initial or final previews.

Acceptance remains Central's independent adjudication. Require:
- valid explicit typed assessments and materiality, exact source/MT/owner and request/replay bindings;
- positive allocation adequacy and distinct consequential findings; independently assessed adequate retained physical-only choice(s), no demonstrated consequential regression from measured preference;
- native application-origin measured preference actually activated; failed or unavailable measured physical authority cannot be substituted by model-origin positive readability (independent supported meaning repair is distinct);
- actual adverse fixed P3 treated according to its failed protected measurement; independent meaning repair, if claimed, requires independent semantic support;
- final sequential reconciliation admits at least one independently adequate protected physical-only gain, actual emitted geometry matches receipt; every accepted step preserves other owners and avoids new display time, new nonpressure conflicts or material worsening. Threshold unchanged: >=15% from >25 CPS or crossing <=25 with >=2 CPS relief. A withdrawal preserves primary and all independent meaning repairs. No new global CPS target.
- report actual paired plain/measured geometry and proposal/comparison input equality. Distinct generated alternatives preclude isolated comparator attribution; do not interpret a favorable whole maximum as proof for every owner. Final binding authority gate uses actual semantic-only baseline and exact sequential combined render chain; explicitly report any paired worsening and its cause. No independent natural generalization claim.
- no promotion merely from structural compliance or an isolated preview. Preserve all negative, invalid, incomplete and successful outcomes.

## T5 — evidence and delivery

Return T1–T5 dispositions with exact candidate/tree/blob, control, prior archive identity, runtime/registry/plan identities, actual source/owner protection, all dispatched/settled/unknown counts, cost, release and preservation. Evidence matrix:
- T1 exact source/import/FFmpeg/Node identities, full compileall/diff-check/backend pytest/frontend test/build logs and exits, actual failures/skips, environment.
- T2 authenticated archive/manifest/plan/count, original and synthetic offline control distinction, offline-controls.json, plan, runtime observations. T3 explicit absence.
- T4 entire private plan/run directories, actual intent/terminal journals and raw native responses, matched choices/typed adequacy/findings/authority, selected rows, checkpoint/report, replay, final reconciliation steps including withdrawals and proof commitments, exact actual ASS/SRT, physical snapshots and physical-authority.json, realization-isolation.json, blinded cases/map, continuation and lifecycle cost/release receipts. Preserve actual partial/error evidence. No local answer-key grading or favorable-case selection.
- T5 owner checkout tracked state unchanged, prior archive and registry unchanged, owned GPU release. Seal an owner-only 0600 tar.gz in scratch outside Git with unique normalized regular member paths, complete exact bytes/SHA256 manifest, source commit/tree/instruction blob. Verify every member and archive after sealing. Return private archive path, bytes, SHA256, manifest SHA256, member count and upload the archive privately in conversation. Exclude full media, weights, secrets, registry contents and unrelated host data. Public-safe evidence only under authorized path, aggregate metrics and commitments, no raw dialogue or private paths. Verify exact carrier parent/tree/changed-path inventory and remote readback. If publication blocked, preserve local archive and report; no alternate mutation.
Report command friction separately from substantive failures. Use all canonical fields: scenario, requested_shape, effective_shape, rewrite_provenance (none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown), event_kind (pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other), execution_effect (not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown), correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate. Actual divergence => COMMANDS_MATCH_HANDOFF=no. Planned PATH is not itself an incident. Empty form:

```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```

Stop at evidence handback; no independent acceptance, PR, deployment or further campaign.

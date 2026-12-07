# Issue 62 — Basalt production candidate qualification

Authority: operator amendment [7471590911](https://github.com/fvanevski/nemovox/issues/62#issuecomment-7471590911); actual screening adjudication [7471431935](https://github.com/fvanevski/nemovox/issues/62#issuecomment-7471431935). Accepted main/deployed control 0ce7b9090ab4982a17c530f9eaae772b4bba3be7, tree d6a614ab571eb31b033b98c34e86e1eddb29cbf8. The local kickoff provides exact candidate HEAD/tree and this instruction blob. Historical research: 229ac34c53705a1779afa7c96c05c1d31a3f429b, tree fa3b55311f2bf7e4d0bf9b52c0a46f2bf21fb05c. Original empirical replacement gate NOT PASSED; operator accepted B0's measured tradeoff, not empirical noninferiority. No new screening, optimization, holdout, forced model comparison or promotion authorization.

## Scope and execution authority

OpenCode Build, ordinary caller-owned isolated host qualification. Central authored implementation; agent executes host-bound integration and verification only. May create detached candidate worktree, private scratch/config, run existing tests, actual ordinary candidate CLI and isolated Studio, capture evidence, resolve routine invocation/environment/path issues and safe already-admitted transient unit recovery. No tracked source/test edits, package installation, downloads, model tuning, live deployment/config changes, production restart, unrelated eviction, remote writes, merge, issue closure or historical cleanup. Stop GPU acquisition on deterministic failures or identity/ownership conflicts; continue independent safe diagnostics and report precise blockers. Preserve original evidence.

## E1 — authenticate and isolate

First verify actual primary role and harness permissions. Launch directory is /workspace/nvidia-transcribe; this is ordinary Build, not typed exact-target assessment. Use native git/gh authority; if live harness requires RTK, raw rtk proxy for complete evidence (never change a literal-fidelity acceptance subject). From OWNER=/workspace/nvidia-transcribe authenticate remote fvanevski/nemovox; record owner HEAD, tree, status and untracked paths before/after. Fetch origin main and issue/62, verify live refs match kickoff, never switch owner. New owner-private scratch (umask 077; mktemp -d) and detached worktree at exact TARGET. Verify git rev-parse HEAD, git rev-parse HEAD^{tree}, git rev-parse HEAD:docs/model-resources/ISSUE_62_PRODUCTION_QUALIFICATION.md, git status --short, complete git diff --name-status --no-renames BASE HEAD, git diff --check BASE HEAD. Preserve exact actual identities and producer exits. Source scope is BASE to TARGET, not a new PR. Historic references in clearly marked #60 documents are not active consumers. Check source/tests/scripts/config active references to retired adapter/module/selector and obsolete research paths; a documented historical citation or negative regression is not a live dependency. Do not remove a live dependency to make a check pass.

From candidate root set PY="$OWNER/.venv/bin/python", STUDIO_PY="$OWNER/.venv-studio/bin/python", PYTHONPATH=src:. for Python commands; for subprocesses use absolute candidate src and root. Authenticate actual executable and module import paths (including scripts, nvidia_transcribe.basalt_runtime, basalt_messages_client, studio_api with appropriate interpreter); no accidental editable import from owner. Use actual existing dependencies. If only isolated package metadata missing, apply the documented narrow GHDEV-10 package metadata recipe only after proving actual producer dependency and identity; no installs or checkpoint relabeling.

## E2 — deterministic Verify (required before GPU)

Run from candidate root with actual interpreters:
- PYTHONPATH=src:. "$PY" -m compileall -q src/nvidia_transcribe scripts tests
- PYTHONPATH=src:. "$PY" -m pytest -ra tests/test_basalt_production_contract.py tests/test_qwen4_rolling.py tests/test_model_resources.py tests/test_resource_lifecycle.py tests/test_selected_gpu.py tests/test_resource_integration.py tests/test_specialist_translation.py tests/test_recording_review.py tests/test_translation_review.py tests/test_semantic_processing.py
- PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" --collect-only -q
- PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" -ra
- PYTHONPATH=src:. "$STUDIO_PY" -m pytest -ra tests/test_studio_api.py tests/test_studio_export_api.py tests/test_studio_exports.py

If full collection needs the Studio dependencies, explicitly partition by actual node identities/interpreter and prove union with no unexplained missing, excluded or duplicated nodes. Preserve complete raw logs and producer exits; unexpected skip, collection failure or nonzero required result is not PASS. Frontend implementation/lockfile unchanged relative to base; reuse prior exact frontend source/lock/test/build evidence if independently authenticated, otherwise candidate web npm run test and npm run build with existing lock-identical installed dependencies in isolated worktree; no npm ci/install. Docs-only frontend delta is not a reason to rebuild production.

Required coverage: exact selected adapter and no fallback, explicit controls/schema/image order and bounds, full cached plus uncached context, native terminal/counter/log correlation and actual retries, failure poison/ownership, rolling identity and invalidation, sticky session failure and verified release, ordinary semantic and MT invariants, source/presentation/physical delivery, Studio/CLI parity. Do not change tests to pass. A substantive failure returns BLOCKED/FAIL with original traceback and actual imports; no live inference.

## E3 — private configuration and host admission

Only if E2 passes. Preserve actual deployed main, owner registry, lifecycle config, Studio process and existing job history. Authenticate live config and current #60 deployment receipt. In scratch make mode-0600 registry/lifecycle copies. Replace only qwen4_local in actual host registry with configs/model-resources.example.json's qwen4_local entry; use actual existing /workspace/basalt checkout, bin/basalt, .venv/bin/python, actual existing Qwen4 NVFP4 Basalt pack and private scratch B0 JSON (copy configs/qwen4-basalt.example.json; set only actual absolute pack locator). Set runtime_config_path to the scratch B0 config. Retain all other actual resources, role mappings, manifest and lifecycle settings; prove visual_inspection exact same selected resource. Do not modify user's Basalt agent config or existing NInfer installation. Actual accepted host MT manifest SHA256 491873e8dd3c639119b8761fdf801b55f57ab3fd6dce5b1e944755ea78003cca, size 7451. Verify actual registered path, owner-private mode and digest; no download/regeneration. Set CANDIDATE_RESOURCES and CANDIDATE_LIFECYCLE to private copies. Set NEMOVOX_MODEL_RESOURCES and NEMOVOX_LIFECYCLE_CONFIG to those exact paths. Authenticate actual common ModelLifecycle lease path and selected journal; preserve that path, no independent scratch lease.

Observe Basalt commit/tree, actual files, B0 settings, interpreter and profiles and current resource snapshot. Prior screening Basalt commit 9671259991637107f107d73179b6fa2c7259a604; actual pack SHA256 713ac2fbcf8e6a97d252fa55feba7a2c21fd347e4c315ddcbc547cddcd8f646c, bytes 34384262390; actual launcher SHA256 e3e0716bca6df981c42a91ed0d541576fca37c3c147b531c89de8647249e8b72; prior native 0.7.0. These are comparison evidence, not permanent pins. A materially different engine/pack/serving profile requires Central adjudication of the changed runtime, not unapproved inference/tuning. Candidate runtime identity additionally binds interpreter/config/source/ancillary files and distribution inventory, so it is not expected to equal the research receipt hash. Binary/source provenance remains UNVERIFIED unless independently established. Actual fresh runtime telemetry, terminal/ownership/release receipts required; don't assume active speculation from configuration.

Use actual /api/jobs persisted state inventory in effective production job root and service process evidence; require no active/queued/unknown job or unresolved selected journal at start. Observe ports 18081 and 8001, GPU and relevant service/trace identities. No kill/evict/restart unrelated services or clear unresolved journal. Capacity per stage MT 24000 MiB, Basalt 27000 MiB under existing lock. Admission can coexist with unrelated workload; actual telemetry and owned release govern. Candidate-only Studio on unused loopback port, same real cooperative lease. Do not start a second production controller. If capacity unavailable, report actual blocker.

## E4 — one fresh ordinary CLI audio + one fresh ordinary isolated Studio AV

These are engineering witnesses, not scored empirical confirmation. Use retained #60 media only if actual file hash matches; no substitute easier witness after results. FR audio /workspace/nvidia-transcribe/outputs/audio/fr/fr_0316_0355_child_voices.wav SHA256 954cbeb0f59d0cad438e43f41c5faed8764b51a4b377b99db7b04c47a1f6cfdf (39 s). JA AV /workspace/nvidia-transcribe/outputs/issue56-ce.KQWNxOsJ/media/studio0.mkv SHA256 f9c73596d3c386928e4704657af4755f71ee592f3089da7bea41dbbb9e59be94 (240.03146 s). Authenticate actual media/audio stream and freeze input/config/output-root identities before execution. If unavailable, stop affected witness and report; independent safe witness may proceed. No repeat of prior screening. Default semantic stages/controls unchanged, no experimental config or overrides; optional mechanisms retain deterministic successor coverage. Record actual live visual/acoustic acquisition status, do not induce extra semantic requests to satisfy a metric.

FR: from candidate root with actual environment above, run once:
```sh
PYTHONPATH=src:. "$PY" -m nvidia_transcribe.cli generate-subtitles "$FR_CLIP" --source-language fr --audio-stream 0 --output-dir "$FR_OUT" --model-resources "$CANDIDATE_RESOURCES"
```
Use actual confirmed ordinal, not invented stream index. Preserve exit/status, original native recording contract, translated.contract.json, translation/review checkpoint and receipt, presentation observations, SRT/ASS/metadata before continuation.

JA: launch isolated candidate API from candidate root via:
```sh
PYTHONPATH="$WORKTREE/src:$WORKTREE" NEMOVOX_STUDIO_JOBS="$PRIVATE_JOBS" NEMOVOX_STUDIO_UPLOADS="$PRIVATE_UPLOADS" NEMOVOX_MEDIA_ROOTS="$JA_MEDIA_DIR" NEMOVOX_CLI_PYTHON="$PY" NEMOVOX_MODEL_RESOURCES="$CANDIDATE_RESOURCES" NEMOVOX_LIFECYCLE_CONFIG="$CANDIDATE_LIFECYCLE" "$STUDIO_PY" -m uvicorn nvidia_transcribe.studio_api:app --host 127.0.0.1 --port "$FREE_PORT"
```
Use new private directories, actual unused loopback port, capture exact PID/start/imports/child CLI binding and private log. POST /api/jobs JSON {"source":{"kind":"path","value":"ABSOLUTE_JA_CLIP"},"task":"subtitles","options":{"source_language":"ja","audio_stream":0}} (actual confirmed audio ordinal). Poll GET /api/jobs/{id}, actual state field to terminal. GET preview and artifacts and actual SRT/ASS download via admitted artifact URLs; verify HTTP/disk digests. Don't count empty preview or missing artifact as success. Preserve actual API job and child exit/log/contract/checkpoints. Stop only this isolated API after job completion; verify no owned residual processes. Production Studio must remain untouched.

For each fresh terminal run verify actual source, occurrence, timing, speaker, modality, language and source ownership; run current validate_translated_rows and validate_deferred_review using actual original contract/schema, retain invocation and output. MT successful required rows and primary receipts, fallback only on objective failed generation, no silent route; compare batch digests and provenance. Canonical review selection/atomic ownership, structured native replies and all actual attempts incl length and retries; wire and native terminal/log/counter correlation receipt, effective effort/budget/answer capacity, cache accounting and native speculation counters, observed identity. Record exact resource stage and service unit/cgroup/process identities where observable while active, startup/release, sampled owned peak, GPU/lease/port/journal and no external-service eviction. Actual expected normal delivery SRT and ASS lineage and physical coverage; any required failed review must not publish successful delivery. Report missing evidence as NOT_ASSESSED, not inferred from configuration. No rerun solely to capture telemetry or improve outputs. Read-only bounded live private observation allowed; never retain shared raw dialogue logs. Keep raw owner-local originals. No unapproved natural source/response transfer. For Central independent semantic review, prepare separate private source-relative evidence (actual rows with primary/final and material candidate/decision evidence, source context, actual prior witness linkage where available). Include every occurrence, not just successes; no agent grading or invented acoustic truth. Compare meaningful new defects to accepted scope; report new consequential residuals for Central decision. No original strict replacement gate re-litigation.

## E5 — continuation and offline rerender (no inference)

On completed FR witness first snapshot immutable fresh receipts and files in private evidence. Resume ordinary public CLI using its admitted original recording.contract.json, original media, same actual output root and settings, no --fresh-translation. Before execution use the following explicit verification-only launcher outside worktree (private); it raises on any attempt to acquire inference, and its exit cannot be success after an attempted boundary call:
```python
import sys
from nvidia_transcribe.resource_lifecycle import ModelLifecycle
from nvidia_transcribe.basalt_messages_client import BasaltMessagesTextClient
from nvidia_transcribe.cli import main
attempts = []
def deny(*args, **kwargs):
    attempts.append("forbidden inference boundary")
    raise RuntimeError("verification-only: unexpected inference")
ModelLifecycle.endpoint = deny
ModelLifecycle.worker = deny
BasaltMessagesTextClient.complete = deny
try:
    rc = main(sys.argv[1:])
finally:
    print("FORBIDDEN_INFERENCE_ATTEMPTS=" + str(len(attempts)))
    if attempts:
        raise SystemExit(3)
raise SystemExit(rc or 0)
```
Run from candidate root via actual PY with PYTHONPATH=src:.; args are generate-subtitles "$FR_CLIP" --recording-contract "$FR_RAW" --source-language fr --audio-stream 0 --output-dir "$FR_OUT" --model-resources "$CANDIDATE_RESOURCES" (same confirmed ordinal and effective settings). This is a negative execution guard, not a substitute result; normal validators must run. Compare source and MT/review selected receipts, no new completed calls or owned start, selected English and delivery lineage; if normal cache admission declines, preserve mismatch and stop, no inference replay. Use same launcher on a fresh isolated render copy containing exact admitted translated.contract.json and presentation.observations.json, ordinary public generate-subtitles --re-render --output-dir "$RENDER_DIR" --model-resources "$CANDIDATE_RESOURCES" with actual matching render options. No original media or inference. Compare SRT/ASS and contract/lineage, report actual differences. Keep fresh evidence before any continuation/rerender overwrite.

## E6 — evidence and terminal handback

Evidence matrix: E1 source/authority exact SHA/tree/blob, diff, import and owner preservation; E2 complete deterministic results with counts/collection/exit and applicable frontend evidence; E3 observed actual config/runtime/lease/capacity, production/job/service before and after; E4 terminal actual CLI/Studio outputs and original required source/MT/review native receipts, release/trace privacy, artifact GET/readback, actual costs and all failure details; E5 verification-only launcher digest, zero-attempt exit and exact continuation/rerender digest/lineage comparison; E6 archive inventory, privacy and terminal dispositions. Separate required vs supporting; NOT_RUN, BLOCKED, FAIL, NOT_ASSESSED are explicit. Source/MT/ownership/privacy/verified release/delivery integrity failures are blockers, not accepted semantic residuals. Complete evidence is not Central semantic acceptance or permission to deploy.

Return one consolidated screened owner-private operational archive and separate owner-private semantic evidence archive, only to Central/operator, never GitHub. Keep raw host/private inputs, media, requests, responses and logs locally under protected paths. Screen for credentials/secrets/unrelated dialogue, no model weights or whole media. Include original relevant sanitized receipts and actual artifact digests, explicit omission reasons, not projections pretending to rehash absent raw bytes. Semantic archive only operator-authorized natural text; never publish. Use unique safe regular paths (no duplicates, traversal, links), manifest exact path/bytes/SHA256 per payload and noncircular SHA256SUMS, verify all member bytes before handback, outer byte count/hash and 0600 modes. Retain private roots and original fresh outputs, do not delete them. Report exact paths and hashes, test counts/exits, SOURCE_IDENTITY, E1..E6, FINAL=PASS_CANDIDATE_ENGINEERING_EVIDENCE|BLOCKED|FAIL, unresolved criteria and actual production preservation. Central independently reviews and adjudicates semantic and engineering gates. Do not push, merge, deploy, close or start another campaign.

Canonical GHDEV-10 friction ledger (return complete event fields; distinguish substantive defects and invocation recovery):
```yaml
COMMAND_SHAPE_FRICTION:
  encountered=<yes|no>
  events:
    - scenario=<short repository/task scenario key>
      requested_shape=<bounded command/invocation shape submitted by the agent/tool call, sanitized of secrets>
      effective_shape=<bounded post-hook/runtime command actually executed or rejected|same-as-requested|unknown>
      rewrite_provenance=<none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown>
      event_kind=<pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other>
      execution_effect=<not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown>
      correction_or_annotation=<bounded correction code, decisive error, or guard annotation text>
      replacement_shape=<successful corrected requested/effective shape|none>
      recipe_reference=<GHDEV-10 recipe key used|none>
      resource_reference=<plugin/repository resource used to recover|none>
      contract_conflict=<yes|no|uncertain>
      durable_gap_candidate=<yes|no|uncertain>
  omitted_sensitive_values=<yes|no>
```
Empty form:
```yaml
COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"
```

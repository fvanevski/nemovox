# Issue #60 — Slice B Central staging and bounded local validation

**Release state: OFFLINE_VALIDATION_ONLY. Not a completed Slice B candidate, not a Slice C release.**

Central has staged the source mechanisms and removal of the active Riva selector/dispatch and legacy default review binding. The remaining clean-forward removal and successor regression migration are Central-owned. Do not implement missing features, repair product semantics, delete old fixtures, or activate this head. This offline pass is useful to obtain actual runtime-bound CPU results from the staged source while avoiding a premature full-suite or live qualification campaign. It is not required to repeat Slice A.

## Authority

- Repository: fvanevski/nemovox; issue #60; branch issue/60.
- Slice B starting parent: `020469ec828686b0987aabc22c30a825b94df5bf`.
- Staged implementation head before this handoff: `5ce915dda2147ca5ec56f1f596ea1a6613c2e94d` (tree `26492849a38d82aa81f564a5bc3e53c95388dd97`).
- Accepted main control: `9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc`.
- Exact execution HEAD/tree and this document's blob are supplied by Central in the kickoff; authenticate them, do not infer from an abbreviated SHA.
- Governing architecture: `docs/model-resources/ISSUE_60_CANONICAL_MECHANISM_ARCHITECTURE.md`, AGENTS.md, current issue #60. This handoff narrows execution authorization; it does not override acceptance gates.
- LOCAL_AGENT_PRIMARY=build; MECHANICAL_REMEDIATION=allowed only in scratch; LOCAL_SUBSYSTEM_REMEDIATION=private configuration and host invocation only; SEMANTIC_REMEDIATION=forbidden; REMOTE_UPDATE=forbidden; PR_CREATION=forbidden; LIVE_INFERENCE=forbidden; DEPLOYMENT=forbidden.

## B-E1: exact source, isolation, and configuration preparation

Use native git (rtk proxy git if required by the harness; preserve exact output/exit). From the authenticated owner checkout at /workspace/nvidia-transcribe, fetch issue/60 and main, verify HEAD and tree against kickoff, record clean/dirty status without altering owner worktree. Use an isolated detached scratch worktree rooted under /workspace, outside deployed jobs. Record actual interpreter paths and import origins. Use owner .venv for Python tests and owner .venv-studio for Studio imports/tests where installed; never install or upgrade dependencies automatically. Set PYTHONPATH to the scratch source for each invocation and use scratch NEMOVOX_STUDIO_JOBS and NEMOVOX_STUDIO_UPLOADS. Capture full raw logs privately.

Prepare a private candidate resource config (0600) by copying the actual operator config into scratch. Remove retired riva_local resources, riva_translation role, and old specialist_review alias; set translation_review to the actual admitted Qwen4 resource, with visual_inspection inherited or explicitly the same admitted binding. Preserve other supported source/ASR/acoustic roles. Remove only the known retired NemoVox legacy review service mapping from a private copy of lifecycle config; no host service changes. Bind primary and fallback manifest_path explicitly to the authenticated existing metadata, SHA256 491873e8dd3c639119b8761fdf801b55f57ab3fd6dce5b1e944755ea78003cca, 7451 bytes. Reconcile Qwen4 registry checkpoint_path to the actual installed operator-approved TOML model checkpoint, not a guessed new path or symlink. Verify registry path equality, engine/config/checkpoint identity and preflight result with existing code, no model startup, no mutable installation changes. If full artifact hashing is expensive, report whether performed and distinguish readiness from full admission. Never expose paths containing credentials or raw private config in screened evidence. Preserve unrelated explicit generic text roles, but do not activate them. Verify baseline owner config and service state remain unchanged.

## B-E2: bounded deterministic validation of Central-authored source

Run from exact scratch worktree with authenticated interpreter and PYTHONPATH. Capture per-command argv, cwd, interpreter, raw exit and exact output. Continue independent safe checks after a failure; do not remediate product source, delete tests, add ignores or alter gate conditions.

- `python -m compileall -q src/nvidia_transcribe` (scratch only).
- `python -m pytest -q tests/test_semantic_processing.py tests/test_recording_review.py tests/test_qwen4_rolling.py tests/test_specialist_translation.py tests/test_model_resources.py` (use actual Python path; separate invocations if needed to preserve failure attribution).
- Inspect CLI help and Options schema; check default specialist translation, balanced review, absent Riva selector, semantic-config parsing, and invalid combinations. Do not launch translation or GPU.
- Studio Python import and bounded schema/config parsing checks; frontend use the repository's existing installed npm scripts for type/build check if dependencies are available in scratch (no network install). Record actual scripts and exits; no production frontend build deployment.
- Inventory remaining tracked references to retired backends, old role names and the retired service, separating deliberate negative tests, historical documents, live consumers, and stale fixtures. Use git grep / native search; Serena only for focused references if available, Probe supplementally, RTK only with retained decisive output. No additional historical evaluation.

Known Central blockers: test_translation.py still imports removed map_language_for_riva; test_connected_units.py, test_translation_review.py, test_studio_api.py, and test_resource_lifecycle.py contain old-path fixture/contract assumptions. Old worker and service template, superseded Issue #60 diagnostic scripts/tests/docs remain tracked. These are not local remediation tasks and the full suite is not yet a valid acceptance run. Do not skip or rewrite tests to assert full-suite success. Central must migrate remaining invariant coverage to the successor, remove only verified obsolete fixtures, finish advisory binding checks on retained request receipts and capacity/effective-setting verification, and update active user documentation. No full-suite/live campaign is authorized at this head.

## B-E3: evidence, not a promotion decision

Return a single private screened tar.gz, mode 0600, manifest and SHA256SUMS with exact bytes and digests. Suggested artifacts: source.json (head/tree/ref before and after), commands.json, tests.json and screened failure excerpts, resource_readiness.json, retirement_inventory.json, restoration.json, disposition.json, MANIFEST.json and SHA256SUMS. Keep raw private files/logs outside shared archive. Do not include raw dialogue, media, request/response payloads, model reasoning, credentials, or unscreened private configuration. Report actual observations, limitations, and no fabricated tests. Archive path and digest in handback. No GitHub evidence upload.

COMMAND_SHAPE_FRICTION: encountered yes/no; events with scenario, requested_shape, effective_shape, rewrite_provenance, event_kind, execution_effect, correction_or_annotation, replacement_shape, recipe_reference, resource_reference, contract_conflict, durable_gap_candidate; omitted_sensitive_values yes/no. COMMANDS_MATCH_HANDOFF yes/no. Include required/included/missing artifact inventory, privacy/integrity checks, EVIDENCE_ARCHIVE_STATUS, EVIDENCE_ARCHIVE_PATH/SHA256/BYTES, EVIDENCE_MANIFEST, and operator attachment instruction.

Disposition: B-E1/B-E2/B-E3 are offline evidence only. Full Slice B readiness requires Central completion of remaining source/fixture/receipt work and exact-head full deterministic gates. Slice C will cover fresh ordinary CLI/Studio integrated qualification, effective native settings, semantic judgments, physical delivery, ownership/restoration, continuation/rerender, and eventual authorized deployment retirement, without repeated historical screening. No PR until a single consolidated candidate is ready. This document is not authorization to proceed to C.

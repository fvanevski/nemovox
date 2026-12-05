# Issue #60 — consolidated production integration and acceptance

## Authority and scope

This is the operator-authorized integration candidate, not an authorization to deploy. Read AGENTS.md, issue #60, and the selected-model/runtime documentation. The exact candidate SHA, tree and release comment are supplied by Central in the kickoff. Accepted control main is 9a0c7e4c1fcb5b663af7d89379eec65a2cde52bc. Protected research refs: issue/58 dba063cb9591e093145cd2b5dbb3c7411e71f9da; issue/56 97b4ce9920cb810893b829a297fa81f89ed5b328; issue/59 92927793eb22f414c355387f4bb068f71853834e; issue/60-decision d9b6922d3a7616db0cfb12151591d7d84486a797.

One consolidated host pass: verify, admit, execute matched ordinary jobs, assess and package. No further specialist benchmarks, holdout access, model acquisition, environment rebuild, source development, PR, merge, deployment or cleanup of retained models/evidence. Central owns any substantive code correction and final adjudication. The local agent may resolve ordinary invocation, path, offline dependency availability and private scratch configuration issues without changing product source or gates. Continue independent safe tasks if one task is blocked.

## E1 — exact candidate and deterministic gates

From /workspace/nvidia-transcribe, fetch exact branches and read remote refs. Create separate detached candidate and accepted-control worktrees in a fresh private scratch directory:
```bash
umask 077
scratch=$(mktemp -d /workspace/nemovox-issue60-integration.XXXXXXXX)
git fetch origin refs/heads/issue/60 refs/heads/main
git worktree add --detach "$scratch/candidate" "$TARGET_HEAD"
git worktree add --detach "$scratch/control" "$ACCEPTED_MAIN"
```
Supply TARGET_HEAD and ACCEPTED_MAIN from the kickoff; verify candidate tree, exact diff inventory, handoff blob and release, and current protected refs. Record owner status and service baseline, including the intentional uncommitted AGENTS.md edit removing the retired Nemotron protection. Preserve it; no stash/reset/checkout changes to owner. Use raw Git output (rtk proxy only when required). All commands must use candidate/control imports, not editable owner sources.

```bash
cd "$scratch/candidate"
py=/workspace/nvidia-transcribe/.venv/bin/python
studio_py=/workspace/nvidia-transcribe/.venv-studio/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
"$py" -c 'import nvidia_transcribe; print(nvidia_transcribe.__file__)'
"$studio_py" -c 'import nvidia_transcribe.studio_api as m; print(m.__file__)'
"$py" -m pytest -q -m 'not gpu' tests/test_specialist_translation.py
"$py" -m pytest -q -m 'not gpu'
"$studio_py" -m pytest -q -m 'not gpu' tests/test_studio_api.py
"$py" -m nvidia_transcribe.cli --help
"$py" -m nvidia_transcribe.cli generate-subtitles --help
git diff --check "$ACCEPTED_MAIN" "$TARGET_HEAD"
```
Include all applicable Studio tests in the Studio interpreter; inspect tracked test inventory for additional Studio modules and run them. In candidate web/, use the existing lock-bound dependencies (offline install via npm ci --offline if needed), run npm test and npm run build. Never update lockfile or install incompatible dependencies to get green. Verify exact producer exits, selected/skipped counts and reasons; do not claim a skipped suite passed. Require deterministic gates before live acquisition. Record baseline failures separately only if independently reproduced at accepted main; do not weaken candidate requirements. No source edits or test changes.

## E2 — exact local resource admission

Authenticate the retained C7/C8 candidate metadata JSON, SHA256 491873e8dd3c639119b8761fdf801b55f57ab3fd6dce5b1e944755ea78003cca, from /workspace/nemovox-issue59-c8.5qt5CHmU/inputs/candidate_metadata.json or the authenticated retained C7 equivalent. Copy exact bytes to a private 0600 scratch file. Authenticate accepted owner config and create private control and candidate config copies. Keep original ASR, source evidence, legacy Riva and Qwen3.8 role bindings. For candidate only, copy the three selected resource definitions and roles from configs/model-resources.example.json into the private derivative; set the two specialist manifest_path fields to the authenticated scratch metadata. No overwrite of owner configuration. Do not copy credential values into evidence. Resolve and verify exact admitted paths, artifact manifests, interpreter/package versions, device, selected settings, Qwen4 binary/config/checkpoint hashes and source-binding limitation using the staged admission helpers and normal registry. No downloads, installs, replacement assets or global environment changes. Preserve existing shared vLLM/FlashInfer environment and old control resources. Verify Hy private overlay is used only with its exact preimage and numerical/overflow proof, not an installed package modification.

Require idle application jobs and safe actual GPU conditions under the original cooperative lease: no competing compute or unknown GPU owner; authorized same-instance KWin exception only. MT 24000 MiB free, Qwen4 27000 MiB free, 22 GiB disk reserve; port 8001 must be unbound for Qwen4. Preserve all unrelated services. No override of the shared lifecycle lock, no manual deletion of selected-unit journal, no stopping unrelated endpoints. Record stage acquisition, actual identities, release, group emptiness, lease and GPU restoration. Any uncertain ownership or release blocks further acquisition. Do not recreate retired Nemotron model or service.

## E3 — prospective ordinary integrated comparison

Before seeing candidate outputs, freeze a private roster of three fresh distinct recording cases, French, Japanese and Mandarin Chinese, with one ordinary CLI audio job and at least one ordinary audiovisual Studio job. The third may use either route. Prefer representative 60–180s dialogue excerpts with real linguistic/context and speaker variation; use locally available operator-authorized media, verified spoken language and chosen audio track, no prior diagnostic/holdout material. No corpus search campaign or arbitrary labeling. Record actual duration, track, source digest, parent provenance, exposure status, matched options, glossary if any, and intended blinded assessment. If suitable fresh data or verified language is unavailable, record the gap and finish independent tasks; do not invent it. Never use reference text to generate translations.

Run accepted main control and candidate sequentially on identical fresh input/settings with independent output roots. Control uses explicit Riva + existing accepted Qwen3.8 review, candidate uses ordinary default specialist + Qwen4. Keep MOSS and source-quality/English-review/render policies otherwise equivalent. Use ordinary CLI and Studio paths, not direct worker probes. For CLI:
```bash
# Run in the corresponding detached worktree; set its own PYTHONPATH.
"$py" -m nvidia_transcribe.cli generate-subtitles "$media" \
  --source-language "$lang" --audio-stream "$track" \
  --output-dir "$out" --model-resources "$config"
```
Control adds --translator riva. Candidate leaves translator default. Preserve actual default review and evidence settings, or matched explicitly selected user options. For Studio launch a separate loopback-only scratch instance per arm using that worktree, .venv-studio/bin/python and uvicorn nvidia_transcribe.studio_api:app, an available non-production port, private NEMOVOX_STUDIO_JOBS, NEMOVOX_STUDIO_UPLOADS, allowed NEMOVOX_MEDIA_ROOTS, NEMOVOX_CLI_PYTHON and NEMOVOX_MODEL_RESOURCES. Confirm actual subprocess imports. Use normal POST /api/jobs, source kind path, task subtitles, verified source_language/audio_stream; control explicitly translator riva, candidate omit translator. Observe terminal job and normal output contracts/artifacts. No production Studio restart, rebind or state reuse. Stop only owned scratch instances; verify release. No concurrent model jobs.

For each arm retain source observation, canonical source/refinement, actual primary and fallback receipts (when applicable), review allocation and generated SRT/ASS, elapsed wall/stage timing, load/inference time, sampled owned memory, token counts where observed, transitions and dispositions. Compare actual source observations; do not infer translation quality from source differences. Require no unauthorized change in source, owner, timing, speaker, modality, occurrence identity or cue lineage. Do not require identical regenerated translation text. If natural required-unit failure occurs, check only eligible batch fallback; if none, record live fallback NOT_EXERCISED, not PASS. Similarly distinguish actual visual/contextual evidence use from unexercised roles. Deterministic failure tests and prior cap evidence do not substitute for integrated live role evidence. Do not intentionally force a failure or tune caps. Stop affected operation on actual failure; no unknown/terminal replay or silent substitutions.

## E4 — independent prospective semantic assessment

Use genuine independent authorized bilingual assessment, blinded to arm, with source-first review of aligned whole linguistic passages/occurrences, separately of actual initial MT and final delivered English. Freeze rubric before outputs: material meaning preservation, omission/addition, polarity, participants, chronology, idioms, names, natural readable English and context. Distinguish source-observation errors from translation/review errors and unsupported changes. Use independent source/reference knowledge; no model self-grading, reference overlap proxy or invented human judgments. Keep original and candidate order labels blinded and preserve actual judgments and adjudication provenance privately. If an eligible reviewer is unavailable, prepare the local blinded assessment packet and mark NOT_ASSESSED; do not block independent engineering verification or claim semantic acceptance.

Acceptance requires complete normal jobs, no new material adverse changes or unresolved unsupported meaning, meaningful gain or justified simplification at preserved quality, no physical integrity regression, practical measured end-to-end cost and safe resource transitions. Report representative limitations and missing coverage. No claim of broad statistical superiority from three cases; report if higher load/elapsed cost changes tradeoff. Central decides final readiness from the actual evidence; no unilateral waiver.

## E5 — continuation and offline delivery

For each successful candidate job perform one normal resume on the same exact input/output/config, verify completed MT/review receipts reused, no new model acquisition for fully complete unchanged work, and preserved selected allocations. Then perform offline generate-subtitles --re-render on the same output directory, using matched rendering options/stem, and verify no inference, no lease acquisition and identical physical SRT/ASS bytes where options and inputs unchanged. Verify retained translated contract and MT receipt hashes; bind each attempt to actual batch receipt, preserve primary/fallback disposition and original native/canonical source. Use staged validation, including connected_units.validate_selected_units when applicable, and actual cue lineage. Review failure salvage/deferred status is not full success. No manual rewriting of output files or cache. Record actual evidence of fallback, contextual review, source evidence, and render paths; no synthetic acceptance claims.

## E6 — preservation and single handback

Re-read protected refs, exact candidate head and owner status, including intentional AGENTS.md edit; verify unrelated services and model assets preserved, original lock available, no selected unit or leaked GPU work, retired checkpoint absent. Preserve all predecessor artifacts. Return one screened owner-private tar.gz, mode 0600, regular safe members, complete manifest and SHA256SUMS with exact byte size, digest and path for operator-mediated upload. E1–E6 dispositions, actual commands/exits, test counts, identity/config hashes, case aggregate dispositions, timings, ownership/restore proof, receipt/cue-lineage integrity and independent assessment aggregates or NOT_ASSESSED. Keep private media, natural/source/reference/candidate text, raw IDs, private prompts/responses, secrets, raw logs and unscreened config out of handback and GitHub. Preserve raw evidence locally. Include canonical COMMAND_SHAPE_FRICTION ledger. No GitHub writes, PR creation, deployment, retirement, or issue closure. Central owns exact-head review and separate authorized release.

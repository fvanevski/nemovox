# Engineering and semantic evidence foundation (#65)

This branch implements the engineering and evidence foundation for #64; execution qualification remains separate. It does not change the accepted semantic selection or model serving policy.

## Deterministic verification

From the candidate checkout with the project CPU interpreter (install Studio extras in the appropriate isolated environment):
```sh
PYTHONPATH=src:. python -m compileall -q src scripts tests
PYTHONPATH=src:. python -m pytest -m "not gpu" -ra
cd web && npm ci && npm test && npm run build
```
Confirm imported package and scripts resolve under the candidate root. The proposed GitHub-hosted workflow runs Python 3.13 plus Studio extras and Node 22 with the committed frontend lockfile. It is not a host/model qualification or self-authenticating control-plane acceptance. Review actual test collection and skips; no fixed historical count requirement.

## Offline comparison replay

Use the existing current-version evaluation driver, with the actual translated contract and native-review-progress/v6 checkpoint from the same run. Preserve original bytes and compute full SHA-256 digests before use. Run in the exact candidate checkout. Choose a new output in an owner-only directory outside Git (mode 0700); the command creates the file exclusively with mode 0600. The contents include private dialogue and model diagnostics; never publish them.

```sh
PYTHONPATH=src:. python -m scripts.evaluate_semantic_review replay-comparisons \
  --contract "$CONTRACT" --contract-sha256 "$CONTRACT_SHA256" \
  --checkpoint "$CHECKPOINT" --checkpoint-sha256 "$CHECKPOINT_SHA256" \
  --output "$PRIVATE_OUTPUT"
```

This first projection reconstructs final-contract-bound comparator decisions using canonical ownership and keyed decision validation; it checks recorded verdicts and exact source/primary/proposal/final selection, including complete atomic allocations. Every retained passage row, including context-only rows, must match the contract's source speaker (local or global fallback) and interval as recorded in the actual comparison request. Explicit unknown metadata is preserved; absent wire fields do not authenticate it. A comparator proposal verdict may still be vetoed in production; the two facts are separate. Rows without final comparison references are explicitly listed and are not evidence that no inference happened. Use the existing audit command for unbound attempts and full request digests. This does not independently validate MT batch receipts, physical cue lineage, native inference runtime provenance or source-relative linguistic truth; those are separate foundation obligations. It does not execute a model, change a checkpoint or grade translation quality.

## Remaining foundation work

- Independently execute and qualify the deterministic workflow and security tests, including all API consumers; separately evaluate aggregate upload/body and downloader redirect/DNS admission boundaries. No storage deletion.
- Qualify the implemented full foundation bundle against retained actual native translated contracts and MT/render receipts, including owner/attempt identity, missing/deferred/failed accounting, private originals and manifest checksums; remedy demonstrated defects centrally.
- Qualify the separate assessment cases/label reconciliation and fixed-findings diagnostic screen. Reuse the existing frozen-case driver for future inference experiments; do not release new scored inference in #65.
- Recover retained private FR/JA/ZH cases and derive bounded future issue scope from actual failure attribution. Historical cases diagnose; independent novel cases qualify future defaults.
- Keep runtime smoke separate from offline replay. Use the worker-specific prospective qualification contract below when a later authorized change actually requires fresh inference.

No new scored inference, merge, deployment, deletion or default promotion is authorized by this foundation work.


## Full offline foundation bundle

The existing driver also exposes `export-foundation`. Supply current native translated contract and review checkpoint, each with explicit SHA-256. Optional MT checkpoint, render metadata, and emitted SRT/ASS each require their own paired hash. Use a new directory outside Git under a private parent. The exporter never opens media or starts inference.

```sh
PYTHONPATH=src:. python -m scripts.evaluate_semantic_review export-foundation \
  --contract "$CONTRACT" --contract-sha256 "$CONTRACT_SHA256" \
  --checkpoint "$CHECKPOINT" --checkpoint-sha256 "$CHECKPOINT_SHA256" \
  --mt-checkpoint "$MT_CHECKPOINT" --mt-checkpoint-sha256 "$MT_CHECKPOINT_SHA256" \
  --metadata "$METADATA" --metadata-sha256 "$METADATA_SHA256" \
  --srt "$SRT" --srt-sha256 "$SRT_SHA256" \
  --ass "$ASS" --ass-sha256 "$ASS_SHA256" \
  --source-root "$PWD" --expected-commit "$CANDIDATE_SHA" --output "$PRIVATE_BUNDLE"
```

Omit an optional path/hash pair when unavailable, not a fabricated empty file. The directory and files are exclusive, mode 0700/0600. Its manifest enumerates payload paths, byte sizes and SHA-256 (not the manifest itself). The exporter admits the actual clean tracked execution commit and validator imports. The report does not infer the historical execution commit from file hashes. Verify actual private membership and hashes with `PYTHONPATH=src:. python -m scripts.evaluate_semantic_review verify-foundation --bundle "$PRIVATE_BUNDLE"`. Inspect private originals before any transfer; do not publish raw evidence, credentials, private paths, media or model assets to GitHub. Retained originals include exact request/schema/response evidence. Only transfer the explicit bounded private bundle through a private channel; GitHub may receive sanitized aggregates. Inputs are frozen by exact byte hash, not guessed fields. Overlay-modified contracts are rejected for native decision attribution; use their actual pre-overlay originals.

MT report uses production validators and retains all actual current batch receipts, required and connected owner attempts. The checkpoint is necessary to count failed optional connected candidates; contract-only success records cannot establish their terminal causes. Physical event reconciliation checks metadata owner membership, effective timing, selected-unit identity, emitted text/timing/style and count; absent formats and missing bytes are explicit. Ordinary render metadata does not hash its original input, so a new manifest is not proof of historical contemporaneity; supply authenticated run provenance separately. No pixel/layout-equivalence or independent semantic truth claim.

`assessment-cases.json` contains source and blinded A/B alternatives, not the model verdict or mapping. Use only this file initially for independent source-relative labels, providing separately authenticated source context/acoustic evidence as required. Labels are a separate JSON document: schema `nemovox-private-assessment-labels/v1`, cases_sha256 (exact file hash), labels array containing case_id, A/B grade (adequate/material_defect/critical_defect/uncertain/unavailable), source_assessment (supported/uncertain/unavailable), first_demonstrated_boundary (source/primary_mt/proposal/comparison_elicitation/comparison_discrimination/selection/delivery/none/unresolved), exposure (development/independent/unknown), rationale and competing_explanations array. Unlabeled cases remain explicit. Use unresolved when causal attribution is not supported.

```sh
PYTHONPATH=src:. python -m scripts.evaluate_semantic_review assess-foundation \
  --cases "$CASES" --cases-sha256 "$CASES_SHA256" \
  --evidence "$EVIDENCE" --evidence-sha256 "$EVIDENCE_SHA256" \
  --labels "$LABELS" --labels-sha256 "$LABELS_SHA256" \
  --source-root "$PWD" --expected-commit "$CANDIDATE_SHA" --output "$ASSESSMENT_OUTPUT"
```

The meaning-priority screen reuses the same stored validated findings, assumes all meaning contrasts potentially material (current schema lacks materiality), and nominates a readability repair rather than admitting delivery. It is diagnostic only. No production selection change, no model-generated labels, no label leakage into generation, no claim of actual quality improvement or full downstream policy replay.

## Security disposition

Host and browser mutation controls precede route/body admission. Declared multipart request envelope above the file cap plus 1 MiB is rejected before parsing; the route independently caps actual copied media bytes. Uploads without Content-Length receive 411, and received multipart bytes must match the declared bounded envelope before parsing succeeds; malformed/understated bodies are rejected. This deliberately excludes unknown-length/chunked upload clients. Concurrent authorized local uploads and aggregate retained storage remain separate limits. No automatic cleanup or storage quota is authorized. Native local clients remain trusted and must send the guard header. URL checks validate the initial public address and correct scheme-default port; yt-dlp can still re-resolve, redirect, or acquire extractor-dependent destinations. Egress enforcement for every downloader connection requires an explicit network isolation/transport design and is a separate residual, not fixed by the browser guard. Do not claim safe LAN/public access. Preserve remote media support; no speculative disabling of an existing feature.


## Runtime smoke tier (prospective, separate from this offline qualification)

The foundation does not change model execution. Reuse the existing admitted deployment evidence at its actual identity; no fresh GPU campaign is required to prove the offline exporter. Future execution releases must explicitly identify a fresh source revision, native interpreter/import origins, registry/lifecycle configuration digests, private output root, actual admitted model files/runtime, frozen representative media/contract hashes and language, and bounded timeout/cost before work. Use the normal pipeline and existing selected-model ownership controls, not a parallel smoke launcher. No implicit downloads, external service mutation or raw public evidence.

| Role | Representative admission and exercise | Required native evidence |
|---|---|---|
| MOSS recording | Actual supported short audio with explicit spoken language through normal process-media; no invented windows or timestamps | Native source ledger, event/speaker/timing status, request/response and recording hash, actual worker and release |
| Hy-MT3 primary | FR/JA/ZH admitted selected specialist rows; include an eligible connected hypothesis | Current request/row/batch receipts, native finish/state and cache counters, actual GPU ownership/release |
| PLaMo fallback | Only a genuinely failed required primary owner in the normal route, or isolated explicitly designated specialist capability test | Exact failed primary and bounded fallback native receipts; no artificial production failure or silent repeat |
| NInfer native text | Actual keyed proposal/comparison under selected bounded controls | Complete structured ownership, native terminal/usage/attempt, actual runtime/config/pack, no unresolved intent, owned release |
| NInfer visual / optional acoustic | An admitted media-bound observation only where configured and justified | Exact crop/frame identity, observed versus unavailable evidence, terminal receipt, no unsupported source change |
| Offline delivery | Same selected native contract via ordinary rerender and emitted SRT/ASS | No acquisition/inference, retained source/MT/review, physical lineage and output receipts |

Read the current README, CLI help and lifecycle/resource contracts at the execution identity to select the normal supported command/flags; use separate project and Studio interpreters where required. An unavailable role or missing actual input is BLOCKED, not a synthetic PASS. Test fake protocol and ownership negatives through CPU tests; native smoke does not establish linguistic accuracy, and model-backed experiments require separately frozen independent controls.

## Baseline assessment and issue-generation outputs

For each retained recording, report original execution identity and artifact coverage; language and actual occurrence/owner denominators; compared, deferred, failed, not-required and not-established occurrence counts; required vs connected native MT state by adapter; physical emitted/overflow/unrenderable counts; model findings and selected outcomes; independently supplied assessment labels, exposure and materiality. The separate assessment summary distinguishes strict comparator choice, diagnostic meaning-priority choice, and actual selected allocation using ordinal source-relative labels; unknown/uncertain source and ungraded repairs are not scored. This is a bounded decision-level screen, not integrated counterfactual delivery, independent truth certification or population estimate. Uncompared occurrences remain in the evidence projection for separate residual review; do not infer proposal adequacy from their absence in the A/B cases.

Classify the earliest demonstrated failure using original evidence; preserve competing explanations and unresolved cases. Derive a future issue only when the affected boundary and intervention have evidence support, prospective controls, meaningful acceptance and cost/stop bounds. Aggregate by recording and language rather than pretending neighboring decisions are IID. No automatic issue creation, tuning or promotion from counts alone.

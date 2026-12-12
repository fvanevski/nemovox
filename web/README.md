# NemoVox Studio

Browser workflow: choose original media or an existing recording contract, select actual spoken language for new media and an audio track, select transcription/translation/subtitles, and choose output/export settings. MOSS recognizes recording-level timed dialogue and anonymous speakers. Ordinary operation does not configure chunk windows, forced alignment or speaker embedding reconciliation.

The backend is the repository's FastAPI Studio service (nvidia_transcribe.studio_api), using the same host resource registry as CLI. Configure actual media/export roots and isolated model workers; see [repository README](../README.md), [application architecture](../docs/ARCHITECTURE.md) and [model resources](../docs/model-resources/CONFIGURATION.md). From web/, install the locked dependencies with npm ci, run npm test and npm run build. Use npm run dev for local frontend development; do not expose private media to untrusted networks. Existing job history is retained. When the explicit source-recovery resource bindings and original media are available, the ordinary subtitle job may acquire bounded acoustic evidence before translation; otherwise the auto path uses native geometry. See [source recovery](../docs/source-reconstruction/SOURCE_RECOVERY.md).

The ordinary translation choice is Hy-MT3 with conditional PLaMo recovery and owned NInfer Qwen4 native Messages review. Other specialist directions are rejected; English-to-English bypasses translation and review. Availability discovery does not acquire a model. Glossary, preview, export and ASS controls remain available.

Studio's managed native reviewer receives recording-wide context and may acquire targeted visual/acoustic observations from the admitted job media. Selected specialist visual inspection uses the exact Qwen4 review binding. Contract-only imports remain text-based unless original media is explicitly admitted by the workflow. See the model-resource configuration documentation.

The shared native workflow records explicit evidence-need decisions and contextual, source-cited advisory entity/terminology interpretations. Caption-only queries can reuse exact observations, and managed review shares the renderer's bounded picture inspection. Source-language captions may support competing wording without changing the original dialogue record.

Automatic ASS layout is the default. Standard and raised layouts are manual overrides. No extra condensation inference is offered. Studio exposes presentation diagnostics, an optional observations export, and emitted ASS intervals when JASSUB is active; the SRT fallback has its own timing. Unknown captions and missing native measurement are explicitly distinguished from measured placement.

Advanced semantic configuration accepts the same versioned JSON object as CLI. Empty/default configuration introduces no additional semantic stage. See [semantic controls](../docs/model-resources/SEMANTIC_CONTROLS.md).

## Local launch

From repository root, after provisioning the existing Studio interpreter and building web/dist, set the private host registry/lifecycle paths, actual CLI interpreter and source import binding. For example:

```sh
export NEMOVOX_CLI_PYTHON="$PWD/.venv/bin/python"
export NEMOVOX_MODEL_RESOURCES="$PWD/configs/model-resources.local.json"
export NEMOVOX_LIFECYCLE_CONFIG="$PWD/configs/model-lifecycle.local.json"
PYTHONPATH="$PWD/src" .venv-studio/bin/python -m uvicorn nvidia_transcribe.studio_api:app --host 127.0.0.1 --port 8765
```

Use an existing deployed service rather than a competing server. One Uvicorn worker, local only. Use 127.0.0.1 or localhost in the browser URL. Native API clients must send X-Nemovox-Request: 1 on POSTs; browser requests use the shared API client. Uploads require Content-Length, with a 4 GiB file cap and at most 1 MiB additional multipart envelope. Foreign origins and arbitrary Host headers are rejected. This is not authentication and does not authorize LAN/public exposure. The #76 candidate rejects retired generic translation and source refinement request selectors. Retained jobs and admitted offline rerender remain available. Host controls and all CLI flags are not per-job UI options. See [Studio architecture](../docs/gui/ARCHITECTURE.md), [outputs](../docs/gui/STUDIO_OUTPUTS.md) and [#70 deployed Studio acceptance](https://github.com/fvanevski/nemovox/issues/70#issuecomment-7537042677).

### Inspect retained review and render another copy

Open a completed job and select **Inspect review and offline delivery**. Current compatible native checkpoints provide receipt-bound pages of complete comparison allocations. Missing or incompatible evidence is explicit. Choose presentation settings and queue an offline rerender to create a separate job without model inference or modifying the parent. Generated subtitle inventory is read-only; automatic deletion is disabled.

The #78 practical context candidate is available through the existing semantic-processing JSON input: `{"version":1,"staged_selection":true,"comparison_context":"practical"}`. The API validates active specialist native review and dependencies; ordinary defaults are unchanged. See [semantic controls](../docs/model-resources/SEMANTIC_CONTROLS.md#78-practical-source-grounded-comparison-opt-in-candidate).

### Schedule-aware subtitle dwell (opt-in)

Enable `--schedule-aware-dwell` on `generate-subtitles`, including offline
rerender, or select Schedule-aware dwell in Studio render options. Disabled
by default. Both SRT and ASS must be requested. The compositor may redistribute
centiseconds within an isolated coarse-text partition only when both ordinary
physical schedules agree and peak reading pressure improves by at least 1 CPS
without creating a new warning crossing. It preserves selected words, original
owner/source timing, first onset, final horizon, lanes and region policy. Initial
estimated allocation bounds remain provenance, not revised acoustic timing.
Joint, overlapping, ambiguous, infeasible, capped or unmeasured automatic
placement cases keep the ordinary schedule. No extra model calls are made.
The optional schedule_aware_dwell metadata records decisions and reasons.

### Owner-bound caption lexical evidence (opt-in)

Set `"lexical_evidence": "linked"` or `"linked_masked"` in the existing
semantic JSON (`--semantic-config` or Studio's semantic controls).
Default `off` preserves ordinary request/checkpoint identity. Supported
with bilingual specialist native review and recording or practical comparison
(including the existing #78 preferred/practical option). Not combined with
narrative/interpretation, continuity smoothing or alternate proposal masking
in this scope. Existing #78 settings are unchanged.

Only the existing supplementary proposal for a singly owned, legible,
same-language caption with verified observation/frame/owner binding can
receive a lexical link. A unique bounded replacement must have matching
flanks; a partial literal is not a replacement utterance. Exact matching
nearby source mentions are read-only contextual links, never entity aliases.
The masked option withholds the initial target draft and its recording-table
primary cell only when the initial candidate repeated primary English, with
no operator translation example in the batch. This is a nomination, not
proof of an error. Both complete actual English alternatives remain visible
to the unchanged comparative selection and hard guards. No source rewrite,
new acquisition, extra generation stage or new evidence cache is introduced.
Unbound, uncertain, broad, connected or ambiguous conflicts retain ordinary
behavior. Review progress retains exact prompts and observations; resume
validates the same projection. This option is not a general caption-ASR
correction or missing-dialogue recovery feature.

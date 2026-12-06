# Model resources

Use `configs/model-resources.example.json` as the template for an ignored local JSON file (select via `NEMOVOX_MODEL_RESOURCES` or CLI `--model-resources`). Default local paths require actual provisioning. Registry roles bind named resources; inspect actual checkpoint, runtime and device before inference.

- `asr`: `moss_events`, model identifier, checkpoint_path, worker_python, device cuda:0. No endpoint or CTC overrides. Select a configured worker using --asr-resource.
- `primary_translation`: `hy_mt3_worker`; `fallback_translation`: `plamo_worker`; both require their exact model/revision directory, worker interpreter, `cuda:0`, and the authenticated private `manifest_path`.
- `translation_review`: `ninfer_qwen4` with exact owned loopback endpoint `http://127.0.0.1:8001/v1` and served identity `chat`. Optional absolute local `engine_path`, `runtime_config_path`, `runtime_cwd` and `checkpoint_path` select the operator-managed Qwen4 installation; defaults are in the example configuration.
- `source_refinement`, `text_translation`: named `openai_chat` endpoint/model resources; optional api_key_env. Source refinement is only an explicit imported-contract operation, not native recognition.
- Optional `speech_activity`: `firered_aed`, model identifier, local checkpoint_path, worker_python, explicit cpu. No default binding.
- Optional `source_overlap`: `pyannote_powerset`, local segmentation checkpoint file and explicit CPU worker.
- Optional `source_challenger`: `whisper_challenger`, local CTranslate2 snapshot and explicit CPU worker.
- Optional `source_voice`: `wespeaker_embedding`, local embedding checkpoint file and explicit CPU worker. See [source recovery](../source-reconstruction/SOURCE_RECOVERY.md) for complete bindings and admission rules.

Text environment overrides TEXT_BASE_URL/TEXT_MODEL apply to the default text binding. Explicit CLI text overrides are last. Never store credentials in config. Unsupported fields or adapters fail closed. Remove retired ASR endpoint env settings and old resource definitions from a private migrated config before using the promoted version.

Optional detector example, add to resources and map roles.speech_activity to its name:

```json
{"adapter":"firered_aed","model":"FireRedTeam/FireRedVAD","checkpoint_path":"/local/admitted/AED","worker_python":"/local/isolated/bin/python","device":"cpu"}
```

Use `assess-source ORIGINAL_MEDIA --recording-contract PATH --output-dir DIR --activity` for non-destructive assessment. Subtitle generation with `--source-quality auto` or `on` and the complete configured recovery role set may additionally acquire bounded evidence and produce an interpreted source contract before translation. Without complete recovery roles, `on` performs explicit activity assessment and `auto` uses geometry.

## Adaptive review resources

`visual_inspection` inherits the selected `translation_review` Qwen4 binding. An explicit alias must resolve to the same resource fingerprint; distinct endpoints are rejected. Shared review/vision use the active owned session. No unowned service is stopped. `--visual-max-frames` (3..8), `--visual-thinking-budget` (1024..4096), `--review-evidence-per-batch` (0..12; zero disables acquisition without disabling text review), and `--review-evidence auto|off` control acquisition. Existing occurrence IDs are required before durable proposal admission. Unavailable resources, confirmed absence of a usable video stream (including attached-picture-only inputs), and fixed out-of-budget acoustic geometry are terminal evidence limitations. The visual provider probes actual media lazily with FFprobe and excludes attached pictures; a confirmed absent stream is recorded as `visual_media_unavailable`, allowing textual comparison without disabling acoustic review. Failed or malformed stream probes are not evidence of absence and remain retryable during acquisition; valid visual extraction uses the corresponding non-attached stream selector. New successful visual receipts bind the actual container-stream index and selector to their digest. Historical successful receipts without stream provenance are reusable only if `v:0` and `V:0` identify the same usable video stream. Retained visual admission fails before any batch or frozen dependent context is used if stream compatibility cannot be established; regenerate incompatible review state with `--fresh-translation`. Unaffected audio-only and ordinary audiovisual progress remains reusable. Transient acquisition failures and exhausted positive per-batch budgets can be retried. HTTP transport retryability follows the text-review policy (408, 429, 5xx and transport interruptions); other HTTP failures propagate to required-review failure. Valid caption-only, scene-only and explicit inspected-frame caption-absence observations are accepted independently, but empty or malformed evidence is not a successful acquisition. Invalid references enter bounded proposal recovery; a retained invalid nomination fails explicitly rather than repeatedly acquiring, and `--fresh-translation` regenerates affected review state. Source media must be explicitly supplied and content-bound. Audio re-observation uses the admitted `asr` resource and selected recording audio stream. Existing Studio jobs with original media use the same CLI pipeline and role registry; imported contracts without admitted video do not follow arbitrary embedded paths. No implicit model downloads or endpoint substitution.

Adaptive review requires explicit per-target evidence dispositions. Visual inspection returns frame-linked literal text separately from scene descriptions; only source-language dialogue captions associated with the occurrence can be cited as alternative wording evidence. The configured resource retains the existing NInfer Messages image transport and xhigh reasoning effort. Caption evidence does not independently authenticate speech, speaker identity or timing.

The native reviewer uses the current `native-review-progress/v5` checkpoint schema with per-stage request receipts and frozen actual advisory context for continuation. Comparative decisions directly own their ordered source, primary and proposal constituents; other passage rows are context-only. The response contract explicitly binds original to machine_translation and proposal to proposed_translation. Successful media acquisition is reusable independently of subsequent semantic refinement. General visual observations carry categories, frame identities, visible descriptions, tentative interpretations and uncertainty. Task focus selects distributed scene or concentrated speech/activity/text sampling within the configured frame budget. Previously observed nearby scene facts are advisory; they do not establish speech, identities or scene continuity. Runtime summaries distinguish real acquisitions from retained/reused observations and initial versus recovery comparison requests.

The former `subtitle_condensation` role and related extra-pass options are retired. Remove that binding from custom registry configurations before using the current CLI; retain resources used by other roles. Automatic ASS presentation is CPU-only and has no model role.


### Review response recovery

Evidence nomination schemas constrain modality and focus together: acoustic and none require
focus none; only visual supports visual foci. Invalid decisions still fail strict admission.
Keyed proposal recovery explicitly diagnoses incompatible focus; if it repeats in a multi-unit
batch, bounded subdivision at existing connected-unit boundaries isolates the failed unit.
Supplementary proposals receive explicit per-occurrence admissible caption IDs, including
empty choices. One keyed recovery of a citation-specific error reconsiders the complete
connected allocation using the same admitted observations, with no new media acquisition.
Persistent failures remain visible and resumable; no invalid citation or partial connected
allocation is admitted.

The current native-review-progress/v5 policy preserves structured discourse nominations and
explicit literal caption contrasts. Prior review progress, including v4, is incompatible; retain compatible primary MT
checkpoints, regenerate review under the current policy, and never edit checkpoint identities
to force reuse. Current-version snapshots bind the actual discourse, scene and caption context;
the existing recording, resource, stream, observation, allocation and decision checks remain.
Rejected responses are not admitted decisions.

### Grounded semantic review and caption routing

Every nominated discourse record requires a structured interpretation (an empty collection is valid).
Accepted records include literal source,
preferred English, sense, contextual referent, model-assessed confidence, evidence basis and
exact alias/context mentions. An alternate source literal requires a cited, occurrence-bound,
source-language caption actually used in the supplementary proposal. That caption can anchor a
single-occurrence alternative; a self-only source reference cannot. Records are advisory
hypotheses, not a canonical entity database or string substitution. Complete structured
nominations with unsupported mention links are retained in the raw nomination receipt but
excluded from comparator advisory terms and the accepted ledger. They do not invalidate
an otherwise complete translation allocation or occurrence-owned caption citations.
A mention may refer to the already-bound target using its actual source literal; every
other mention requires a listed source occurrence and an exact literal anchor. Caption IDs
are not occurrence IDs. The generation schema and nomination/evidence admission are unchanged.
The native comparative request now directly owns its ordered constituents, and v5 decisions replay
against their exact stored context. Incompatible v4 review progress is regenerated; only incomplete
current-version work needs ordinary continuation. Do not edit checkpoint identities.
Competing senses remain
separate; referent hypotheses only project to explicitly cited contextual occurrences.
The existing categorical comparator inspects both exact candidates and their source/evidence,
including materially supported neutral referents and conflicting terminology. No extra
mandatory semantic pass is introduced.

When managed review has admitted original media, it shares one bounded CPU presentation
inspection with rendering (or reuses the retained source-bound document). Caption-only
acquisition uses the dedicated caption focus and fixed literal-retrieval question so matching
requests can reuse exact observations; general text and scene focus remain available. Sampled
bright-stroke regions are unconfirmed candidates, never proof of absence. With at least three
observed absent frames, no conflicting or present evidence and no sampled candidate regions,
low-observed-yield guidance discourages routine caption-only requests without disabling them.
Explicit visually
absent frame IDs are bounded to actual inspected frames; contradictory observations become
unknown, and absence at a frame is not interval or recording absence. If any supporting
frame is contradicted by explicit absence, a caption citation requires at least one
noncontradicted supporting frame whose requested seek intersects the particular target
occurrence. A surviving frame in another occurrence cannot lend eligibility. Raw
observations and their original association unions are preserved. The same admission
rule applies to fresh proposals and retained review receipts; incompatible retained
citations fail closed. The shared
presentation.observations.json may carry caption_frame_observations with frame/receipt hashes
and status, without invented coordinates or literal subtitle text. A positive/conflicting
frame defeats a contradictory interval absence for rendering. No new source timing or speaker
authority is implied. Review context uses immutable sampled/interval inputs and actual
current-run receipts, not mutable self-generated frame facts from a previous run.

## Selected route admission

`src/nvidia_transcribe/selected_models.py` pins the admitted revisions, artifact manifest digests, installed package versions, settings, the selected Qwen4 local installation defaults and the diagnostic evidence head. Reuse the exact retained C7/C8 `candidate_metadata.json` (SHA-256 `491873e8dd3c639119b8761fdf801b55f57ab3fd6dce5b1e944755ea78003cca`) as a private 0600 `specialist-admission.local.json`; set both specialist resources to its actual path. No new model download, metadata regeneration, package install or installed vLLM modification is needed. The private exact-preimage Hy graph compatibility overlay is admitted only with its numerical/overflow proof. PLaMo uses the selected 256-token cap; it is invoked once only for collected objectively failed generation, never after an ownership or process failure. If a required occurrence remains incomplete, preserve receipts and fail the job. Successful primary text is never replaced by fallback. Fresh translation explicitly discards previous attempts; normal continuation reuses exact accepted receipts. The selected Qwen4 role rejects text URL/model/review/visual overrides on required active review. Generic text resources remain available for their independently supported explicit roles, not for contextual English review or automatic substitution. Qwen4 actual binary, config and checkpoint bytes are observed per review execution, not permanently pinned. Binary-to-source and publisher revision provenance remain unverified unless separately established. Release requires integrated semantic and operational qualification, not merely local file presence.

### Operator-managed rolling Qwen4 installation

Update the locally installed compatible Qwen4/NInfer engine and artifact between
jobs without a repository change. The configured resource selects absolute local
engine, TOML, working-directory and checkpoint locations. The example defaults
select qwen4-d7-vl.toml and DFlash2 speculative decoding (operator supplied
configs/qwen4-d7-vl.example.toml: draft_tokens=7, proposal_head=full,
length_policy=adaptive). The selected Qwen4 role requires DFlash2 with a
positive integer draft length; compatible operator-managed tuning remains
rolling between jobs. The attached example retains native generation defaults,
not experimental per-request reasoning controls. Existing explicit private
resource overrides must point to the compatible DFlash2 config; do not silently
fall back to MTP. Requested config is not evidence of active decoding: host
qualification must inspect actual native effective settings and speculation
counters. The operator reported artifact revision
007cddbfff128ee6eeddeb516f978b521c8dcb74; this is historical operator evidence,
not an immutable artifact pin or independently established LFS identity.
The TOML's model path must resolve to the
configured checkpoint, device must remain 0, vision must be enabled and the
owned loopback server identity remains 127.0.0.1:8001/chat. Normal native engine
configuration and model compatibility are still required. Compatible changes
to operator-managed settings are included in the observed identity. Private
request-log redirection is the only semantic TOML derivative. No implicit
download, build, model selection or shared-service adoption is authorized.

The rolling installation is operator-trusted. Observed SHA-256 and size establish
actual file identity, not cryptographic publisher authenticity, model-family
proof or binary-to-source provenance. Host qualification records actual
architecture/quantization/device, Messages/schema/thinking and vision behavior.
The program hashes the resolved engine, config and checkpoint before active
review, checks stat and path continuity before/after requests and release, and
uses the observed identity in review/evidence cache signatures and summaries.
Compatible new bytes may be used by a subsequent job; drift during the active
job is a visible failure. Offline rerender does not require the installation
or rehash it. Existing source and independent primary MT receipt identities are
not tied to future Qwen4 updates. This one source migration may invalidate old
code-bound MT checkpoints; never relabel old checkpoints to force reuse.

The earlier issue #60 checkpoint/build-specific admission campaign is historical;
its evidence stays bound to its original head. No publisher request or pin edit
is required solely for a compatible operator-installed rolling update.

### Meaning-level review authority

Use the canonical selected review workflow with the default ordinary semantic policy. Optional projections, source interpretation, adjudication, conditioning and per-stage reasoning are described in [semantic controls](SEMANTIC_CONTROLS.md). Immutable source, occurrence ownership, caption, uncertainty, atomic allocation, strict response and receipt gates remain mandatory. Reasons and verdicts are fallible evidence, not independent linguistic verification. Incompatible review progress is invalidated without relabeling old receipts.

### Promotion migration

In a private copy of the actual host registry, remove the retired `riva_translation` role and worker resource; remove `specialist_review` alias and map `translation_review` directly to the selected Qwen4 resource. Remove the retired application-owned text-review unit mapping from the lifecycle config. Preserve unrelated supported bindings. Retain the authenticated mode-0600 MT manifest and reference its actual path. Reconcile actual local Qwen4 engine/TOML/checkpoint paths; TOML `engine.max_context` must be an explicit positive integer greater than 256. Configuration checks do not prove runtime behavior. Keep the deployed control untouched until separately authorized promotion; then remove verified retired application service definitions and selectors, not shared weights, media or environments.

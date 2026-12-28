# Model resources

Use `configs/model-resources.example.json` as the template for an ignored local JSON file (select via `NEMOVOX_MODEL_RESOURCES` or CLI `--model-resources`). Default local paths require actual provisioning. Registry roles bind named resources; inspect actual checkpoint, runtime and device before inference.

- `asr`: `moss_events`, model identifier, checkpoint_path, worker_python, device cuda:0. No endpoint or CTC overrides. Select a configured worker using --asr-resource.
- `primary_translation`: `hy_mt3_worker`; `fallback_translation`: `plamo_worker`; both require their exact model/revision directory, worker interpreter, `cuda:0`, and the authenticated private `manifest_path`.
- `translation_review`: the default reasoning resource, `ninfer_qwen4` or `basalt` (see [reasoning uses](#reasoning-uses)). `ninfer_qwen4` requires the exact owned loopback endpoint `http://127.0.0.1:18082/v1` and served identity `chat`. Optional absolute local `engine_path`, `runtime_config_path`, `runtime_cwd` and `checkpoint_path` select the operator-managed Qwen4 installation; defaults are in the example configuration.
- Optional `speech_activity`: `firered_aed`, model identifier, local checkpoint_path, worker_python, explicit cpu. No default binding. When bound, ordinary recognition also uses it for the [opening check](../source-reconstruction/NATIVE_DIALOGUE.md#opening-check); without it that check does not run.
- Optional `source_overlap`: `pyannote_powerset`, local segmentation checkpoint file and explicit CPU worker.
- Optional `source_challenger`: `whisper_challenger`, local CTranslate2 snapshot and explicit CPU worker.
- Optional `source_voice`: `wespeaker_embedding`, local embedding checkpoint file and explicit CPU worker. See [source recovery](../source-reconstruction/SOURCE_RECOVERY.md) for complete bindings and admission rules.

NemoVox rejects `TEXT_BASE_URL`, `TEXT_MODEL`, `source_refinement`, `text_translation`, `openai_chat` resources and generic endpoint/model or named review/vision CLI overrides (#76, deployed). The lifecycle v1 services mapping must be empty. Prior generic translation directions and legacy source rewrite are retired and not migrated to Qwen4. Existing translated artifacts remain eligible for offline delivery under the normal admission rules; prior requests are historical, not current submit authority.

Optional detector example, add to resources and map roles.speech_activity to its name:

```json
{"adapter":"firered_aed","model":"FireRedTeam/FireRedVAD","checkpoint_path":"/local/admitted/AED","worker_python":"/local/isolated/bin/python","device":"cpu"}
```

Use `assess-source ORIGINAL_MEDIA --recording-contract PATH --output-dir DIR --activity` for non-destructive assessment. Subtitle generation with `--source-quality auto` or `on` and the complete configured recovery role set may additionally acquire bounded evidence and produce an interpreted source contract before translation. Without complete recovery roles, `on` performs explicit activity assessment and `auto` uses geometry.

## Reasoning uses

Every call to a reasoning model is a named use. The optional top-level `reasoning` section sets how each one runs. The example configuration lists all of them with the built-in values, so any entry can be edited, copied or deleted: an omitted use or field keeps its built-in value.

```json
"reasoning": {
  "visual_evidence": {"effort": "xhigh", "thinking_budget": 8192, "max_tokens": 12288},
  "term_consistency": {"resource": "qwen4_local", "effort": "low"}
}
```

| Use | What it does | Effort | Thinking | Answer limit (includes thinking) |
|---|---|---|---:|---:|
| `recognition_names` | proposes misheard names to listen for again | low | 2048 | 8192 |
| `burned_captions` | reads burned-in caption sheets | none | 0 | sized per sheet |
| `picture_cards` | finds and checks story cards in the picture | none | 0 | 512 scan, 256 check |
| `visual_addressee` | who a line is spoken to, from frames | high | 8192 | 12288 |
| `visual_evidence` | answers a review question from frames | xhigh | 8192 | 12288 |
| `proposal` | reviews a batch of translated lines | high | 16384 | 24576 |
| `evidence_proposal` | revises lines after new evidence | high | 16384 | 24576 |
| `comparison` | judges each revision against the original | high | 16384 | 24576 |
| `corrective_generation` | rewrites a line both versions got wrong | high | 8192 | 12288 |
| `corrective_assessment` | judges that rewrite | xhigh | 8192 | 12288 |
| `term_consistency` | one English rendering per recurring term | high | 16384 | 24576 |
| `sign_translation` | reviews on-screen sign translations | high | 2048 | 8192 |
| `narrative_context`, `continuity_smoothing`, `interpretation`, `adjudication` | optional semantic stages | xhigh, xhigh, low, low | 2048, 1024, 2048, 1024 | 16384, 8192, 8192, 8192 |

- `effort` is `none`, `low`, `medium`, `high` or `xhigh`. `none` turns thinking off. A model may lack a level (Qwen4 on Basalt has no `medium`). The running model reports its levels, so the job then stops before sending that request; the level is never changed for you.
- `thinking_budget` is 0 with `none`, otherwise at least 1024. `max_tokens` covers thinking and answer together, and part of it is reserved for the answer. When only `thinking_budget` changes, the limit is recalculated so the answer keeps its built-in room.
- `resource` names any configured `ninfer_qwen4` or `basalt` resource. Without it the use runs on the `translation_review` resource.
- **Default models.** `translation_review` is `qwen4_basalt`; `picture_cards` and `visual_addressee` use `qwen4_local` (NInfer), which found more real cards and made fewer unsupported addressee claims in the #189 comparison. These two exceptions apply only while `translation_review` is left at its default. A configuration that sets `roles.translation_review` gets every use on that resource, except those its own `reasoning` section names.
- A per-run `--semantic-config` stage setting wins over this section for `proposal` (also `evidence_proposal`), `comparison`, `interpretation` and `adjudication`.
- Unknown uses, unknown keys and impossible limits are refused when the configuration loads. A chosen resource whose files are missing is refused before recognition starts.
- Settings and the actual runtime are bound into each stage's checkpoint, so answers made with other settings are never reused. After a change the stage runs again. The exceptions are `narrative_context` and `continuity_smoothing`: when enabled, they stop and ask for a fresh output directory after a change to their own or any other review setting; offline rerender checks earlier answers with the settings they were made with.

### More than one model

Two reasoning models do not fit on the GPU together, so using a different model means stopping one server and starting the other. Review works batch by batch: a separate model for `visual_evidence`, `comparison`, `evidence_proposal` or the corrective uses can switch twice or more per batch, and each switch is a full model load. `recognition_names`, `burned_captions`, `picture_cards`, `visual_addressee`, `term_consistency` and `sign_translation` run once per episode, so a separate model there costs one or two loads. The run's `owned_selected_stages` receipts list every session with the uses it served and its start-up time.

### Basalt resources

```json
"qwen4_basalt": {
  "adapter": "basalt",
  "endpoint": "http://127.0.0.1:18082/v1",
  "model": "chat",
  "runtime_cwd": "/workspace/basalt",
  "engine_path": "/workspace/basalt/bin/basalt",
  "runtime_config_path": "/workspace/basalt/basalt_config.qwen4-unbound-dflash2.json",
  "checkpoint_path": "/workspace/models/nokeepai-Qwen4-35B-A3B-Unbound-Basalt/Qwen4-35B-A3B-Unbound-NVFP4-PLE-Q8_0.basalt"
}
```

All four paths are required. The server configuration must be version 2 with exactly one model, alias `chat`, `max-running` 1, the same `.basalt` file as `checkpoint_path`, and no API key. Options that dump or trace requests to files, `adapter`, `base` and `vision-exe` are refused. Its other engine and model settings are used unchanged, except that the on-disk conversation cache is always off. The file itself is only read: each session runs from a private copy on the owned port. See [Basalt sessions](LIFECYCLE.md#basalt-sessions).

## Adaptive review resources

`visual_inspection` inherits the selected `translation_review` binding. An explicit alias must resolve to the same resource fingerprint; distinct bindings are rejected; give `reasoning.visual_evidence` its own `resource` instead. Shared review/vision use the active owned session. No unowned service is stopped. `--visual-max-frames` (3..8), `--review-evidence-per-batch` (0..12; zero disables acquisition without disabling text review), and `--review-evidence auto|off` control acquisition. Existing occurrence IDs are required before durable proposal admission. Unavailable resources, confirmed absence of a usable video stream (including attached-picture-only inputs), and fixed out-of-budget acoustic geometry are terminal evidence limitations. The visual provider probes actual media lazily with FFprobe and excludes attached pictures; a confirmed absent stream is recorded as `visual_media_unavailable`, allowing textual comparison without disabling acoustic review. Failed or malformed stream probes are not evidence of absence and remain retryable during acquisition; valid visual extraction uses the corresponding non-attached stream selector. New successful visual receipts bind the actual container-stream index and selector to their digest. Historical successful receipts without stream provenance are reusable only if `v:0` and `V:0` identify the same usable video stream. Retained visual admission fails before any batch or frozen dependent context is used if stream compatibility cannot be established; regenerate incompatible review state with `--fresh-translation`. Unaffected audio-only and ordinary audiovisual progress remains reusable. Transient non-inference acquisition failures (such as media probe or frame extraction failures) and exhausted positive per-batch budgets can be reconsidered under the existing evidence policy. For the selected NInfer route, every physical POST requires positive native terminal correlation. HTTP errors, transport interruptions or other unverified native outcomes fail required review and preserve the unresolved private attempt intent; do not retry those requests in the same job, including with `--fresh-translation`. Only a verified native length stop permits the bounded completion retry. Preserve the unresolved intent for adjudication; see [lifecycle](LIFECYCLE.md). When a batch's self-referencing caption nominations exceed the remaining per-batch slots, they are packed (guarded-auto, #119): chronological near-equal packs of at most `max_frames//2` lines share one physical visual request, each line receives its own share of frames, and a reading is attributed to a line only when all its frame IDs belong to that line; readings spanning lines are withheld and counted. Other nominations keep their single requests and share the same budget. A packed line whose frames were inspected but yield nothing attributable is the terminal limitation `caption_pack_unattributed`: its group proceeds through ordinary review and is not reacquired. When the trigger does not fire, requests and checkpoints are unchanged. Valid caption-only, scene-only and explicit inspected-frame caption-absence observations are accepted independently, but empty or malformed evidence is not a successful acquisition. Invalid references enter bounded proposal recovery; a retained invalid nomination fails explicitly rather than repeatedly acquiring, and `--fresh-translation` regenerates affected review state. Source media must be explicitly supplied and content-bound. Audio re-observation uses the admitted `asr` resource and selected recording audio stream. Existing Studio jobs with original media use the same CLI pipeline and role registry; imported contracts without admitted video do not follow arbitrary embedded paths. No implicit model downloads or endpoint substitution.

Adaptive review requires explicit per-target evidence dispositions. Visual inspection returns frame-linked literal text separately from scene descriptions; only source-language dialogue captions associated with the occurrence can be cited as alternative wording evidence. The configured resource retains the owned Messages image transport and, by default, xhigh reasoning effort. Caption evidence does not independently authenticate speech, speaker identity or timing.

The native reviewer uses the current `native-review-progress/v7` checkpoint schema with per-stage request receipts and frozen actual advisory context for continuation. Comparative decisions directly own their ordered source, primary and proposal constituents; other passage rows are context-only. The response contract explicitly binds original to machine_translation and proposal to proposed_translation. Successful media acquisition is reusable independently of subsequent semantic refinement. General visual observations carry categories, frame identities, visible descriptions, tentative interpretations and uncertainty. Task focus selects distributed scene or concentrated speech/activity/text sampling within the configured frame budget. Previously observed nearby scene facts are advisory; they do not establish speech, identities or scene continuity. Runtime summaries distinguish real acquisitions from retained/reused observations and initial versus recovery comparison requests.

The former `subtitle_condensation` role and related extra-pass options are retired. Remove that binding from custom registry configurations before using the current CLI; retain resources used by other roles. Automatic ASS presentation is CPU-only and has no model role.


### Review response recovery

Evidence nomination schemas constrain modality and focus together: acoustic and none require
focus none; only visual supports visual foci. An incompatible request is corrected when its
intent is unambiguous and otherwise withdrawn; the translation is kept either way, and the
outcome is recorded in `evidence_request_admissions` (see `SEMANTIC_CONTROLS.md`).
Supplementary proposals receive explicit per-occurrence admissible caption IDs, including
empty choices. One keyed recovery of a citation-specific error reconsiders the complete
connected allocation using the same admitted observations, with no new media acquisition.
Persistent failures remain visible and resumable; no invalid citation or partial connected
allocation is admitted.

The current native-review-progress/v7 policy preserves structured discourse nominations and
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
The native comparative request now directly owns its ordered constituents, and v6 decisions replay
against their exact stored context. Incompatible v4 review progress is regenerated; only incomplete
current-version work needs ordinary continuation. Do not edit checkpoint identities.
Competing senses remain
separate; referent hypotheses only project to explicitly cited contextual occurrences.
The native shared-fidelity comparator assesses both exact candidates against shared source-relative criteria, including supported neutral referents and conflicting terminology. The application derives selection deterministically; the diagnostic reason is not a second verdict. Diagnostic comparison reasons are bounded separately (1–4,000 characters, nonblank); criterion, source and typed adequacy bases remain bounded to 1,000 characters. A changed proposal with a newly generated bracketed uncertainty tag is withdrawn for that row alone (the row keeps primary MT); a corrective repair containing one is rejected. Independent CPU acoustic review was not promoted; existing same-MOSS and visual review acquisition behavior is unchanged. See [semantic controls](SEMANTIC_CONTROLS.md). No extra
mandatory semantic pass is introduced.

When managed review has admitted original media, it shares one bounded CPU presentation
inspection with rendering (or reuses the retained source-bound document). Caption-only
acquisition uses the dedicated caption focus and fixed literal-retrieval question so matching
requests can reuse exact observations; general text and scene focus remain available. Sampled
text-like bright-stroke regions are unconfirmed candidates, never proof of absence. With at least three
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

`src/nvidia_transcribe/selected_models.py` pins the admitted revisions, artifact manifest digests, installed package versions, settings, the selected Qwen4 local installation defaults and the diagnostic evidence head. Reuse the exact retained C7/C8 `candidate_metadata.json` (SHA-256 `491873e8dd3c639119b8761fdf801b55f57ab3fd6dce5b1e944755ea78003cca`) as a private 0600 `specialist-admission.local.json`; set both specialist resources to its actual path. No new model download, metadata regeneration, package install or installed vLLM modification is needed. The private exact-preimage Hy graph compatibility overlay is admitted only with its numerical/overflow proof. PLaMo uses the selected 256-token cap; it is invoked once only for collected objectively failed generation, never after an ownership or process failure. If a required occurrence remains incomplete, preserve receipts and fail the job. Successful primary text is never replaced by fallback. Fresh translation explicitly discards previous attempts; normal continuation reuses exact accepted receipts. The selected Qwen4 role rejects text URL/model/review/visual overrides on required active review. Independent generic roles are retired (#76) rather than redirected to Qwen4; review and vision share the same admitted native resource. Qwen4 binary and configuration content and checkpoint installation identity are observed per review execution, not permanently pinned. Binary-to-source and publisher revision provenance remain unverified unless separately established. Future changes require appropriately scoped semantic and operational qualification, not merely local file presence. The selected NInfer integration is deployed and accepted within the amended #67 engineering/strategic scope ([final acceptance](https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523222263)); independent quality and binary-to-source provenance remain separate.

### Operator-managed rolling Qwen4 installation

Operator-managed NInfer D7-VL: Neroued Qwen4-35B-A3B pack, DFlash2 full/adaptive draft 7, INT8 KV, FP32 linear state, disk PLE, context 262144, vision enabled, one active request, 3 GiB memory headroom, prefix reuse with checkpoint interval 16384 and no host cache. Use the actual installed TOML; see `configs/qwen4-d7-vl.example.toml`. Explicit bounded greedy Messages controls override server generation defaults. The application preserves its conservative answer reserve and never silently falls back.

Observe actual executable and TOML content plus resolved model-pack path and filesystem identity (device, inode, size, mtime and ctime) per execution. The `ninfer_qwen4_installation/v5` policy does not read or hash checkpoint contents during ordinary admission, cache-only continuation or native qualification. Receipts explicitly mark checkpoint content verification `not_performed`; the installation identity is a commitment to path/stat, not a weight digest. Optional explicit integrity diagnostics remain separate, and neither observation attests loaded GPU weights. A new policy generation or observed file replacement/change invalidates incompatible review and visual progress; do not relabel old receipts. An unresolved attempt remains blocking across policy changes. Derive only the dedicated loopback port 18082, fresh private per-session authentication key and private request-log destination in the launched TOML; preserve every other parsed template setting. The resident port 8001 and operator-managed template remain untouched. Changes between jobs require qualification. No alternative backend or existing listener adoption. Binary/source and publisher provenance are separate claims: the runtime checkout's commit/tree is recorded in the receipt as a diagnostic but is neither part of the execution identity nor a gate, so a source pull without a rebuild does not stop a run or invalidate progress; a rebuilt engine changes its content hash and does.

### Meaning-level review authority

Use the canonical selected review workflow with the default ordinary semantic policy. Optional projections, source interpretation, adjudication, conditioning and per-stage reasoning are described in [semantic controls](SEMANTIC_CONTROLS.md). Immutable source, occurrence ownership, caption, uncertainty, atomic allocation, strict response and receipt gates remain mandatory. Reasons and verdicts are fallible evidence, not independent linguistic verification. Incompatible review progress is invalidated without relabeling old receipts.

### Accepted NInfer baseline and future candidate qualification

The #62 Basalt deployment is historical. The [#67 final accepted NInfer route](https://github.com/fvanevski/nemovox/issues/67#issuecomment-7523222263) is the operational control; refresh exact live config, assets and runtime before qualification. Preserve retired unresolved intents, not a dual serving path.

For future candidate qualification use a private registry copy of the actual accepted config, changing only the prospectively authorized binding/settings. Explicit `ninfer_qwen4` registry endpoints use `http://127.0.0.1:18082/v1` (migrated in #86). The operator-managed server TOML is an observed template (its loopback port may be 8001 or 18082), never the launched configuration: the private per-session derivative sets 18082 and a fresh internal key. Do not put API keys in the registry or change the resident LLM/LiteLLM/Hindsight configuration. The new runtime identity intentionally differs from the historical binding; historical unresolved attempt intents remain blocking. Preserve all unrelated supported bindings, visual inheritance, admitted specialist manifest and cooperative lock. Do not modify the deployed registry, services, user outputs or external model installations before separate activation. Keep unresolved intents and ownership journals blocking.

### Explicit non-speculative reliability profile

The operator-managed Qwen4 TOML may explicitly select the upstream-supported
`[speculative]` profile `backend = "none"`, with `draft_tokens = 0` and
`length_policy = "default"` optional; omit proposal-head and other draft
settings. DFlash2 remains the unchanged installed/default profile unless a
separate measured qualification and operator activation selects otherwise.
This profile is not a per-request fallback. Its actual TOML bytes participate
in the runtime identity, so incompatible review evidence is not silently
reused. Endpoint, model pack, vision, ownership, authentication and admission
requirements are unchanged.

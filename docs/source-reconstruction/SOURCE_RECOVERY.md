# Selective source recovery: production integration and qualification

## Current contract

The primary MOSS recording request, raw native generation, native ASR checkpoint,
and original occurrence inventory are unchanged. Source recovery precedes
refinement, Riva, contextual review and rendering. With complete explicitly
configured acoustic roles and original media, the ordinary CLI/Studio auto
path uses bounded independent CPU activity, raw powerset overlap detection,
native geometry and selected MOSS/Whisper segment evidence. Otherwise auto is
geometry-only. On requires original media and FireRed activity; it also uses
recovery when the full role set is present. Off skips acquisition. No automatic
download, model substitution, named character identity or destination-subtitle
access. The explicit assess-source command remains non-destructive diagnostics.

Application-owned CPU source-evidence identity and inference subprocesses
explicitly set `PYANNOTE_METRICS_ENABLED=0` before imports and model loading,
including overlap and optional voice-embedding adapters. This overrides an
inherited enable setting independently of the existing Hugging Face offline
and telemetry flags, without changing the caller environment, shared pyannote
installation or model assets. This is a worker-scoped telemetry opt-out, not
a general network sandbox or a change to recovery/translation policy.

The scheduler groups nearby overlap observations, apportions at most 12 crops
and 180 seconds across overlap, timing and uncovered-speech causes, at most
24 seconds per crop; short gaps (up to 1.5 s) compete in their own round-robin
bucket rather than being starved by longer gaps. Excess nominations remain recorded. CPU Whisper uses
bounded mixed crops, not full-recording transcription. MOSS uses the existing
managed local worker and checkpoint, not a different primary recognizer.
A crop must have exact parent PCM identity and a measured sample offset.
A source-language MOSS observation must have a temporally and lexically
corresponding independent segment and relevant activity. A secondary addition
also requires overlap evidence and a different concurrent crop-local observation
matching an already-present native line. For secondary insertion only, a
distinctive exact phrase unique in both recognizers may corroborate identity
despite segment-boundary skew: at least five normalized characters, at least
0.25 s common timing, onset and end disagreement at most 1 s, plus existing
independent quality, activity, duplicate, overlap and concurrent-primary
gates. This is not independent agreement on exact acoustic boundaries and
does not apply to timing correction or uncovered-speech admission.
A detector alone cannot add words. Strict admission can abstain on real
speech; report unresolved cases explicitly.
Do not mistake thresholds or source script checks for calibrated truth.

Two corroborated disjoint same-phrase observations may split a coarse native
event; one original ID survives, additional IDs are deterministic, and original
wording/interval/speaker remain in the immutable native ledger. A single materially
different interval requires two matching segment estimates and positive activity.
No VAD-only trimming or fabricated word timing. A source recovery insertion has
no fabricated recording speaker: crop labels are local, and the inserted row has
a distinct unresolved effective label.

Optional CPU WeSpeaker selects at most 96 individual nonconcurrent speech
events, at most three per native label. Eligible advisory events are 1.5–18 s,
with at least 70% speech activity and at most 15% combined singing/overlap.
Music-masked or shorter events are advisory only. Automatic provisional
reassignment still requires the target and every supporting/contradicting
anchor to satisfy the original 4 s minimum and at most 15% combined music,
singing and overlap. Two candidate anchors must support the target,
and two coherent native-label controls must contradict it before a provisional
occurrence-level reassignment. Anchors cannot themselves be changed or proposed,
and a conflicting concurrent candidate label blocks the assignment. Thresholds
are uncalibrated; singleton or uncertain cases remain advisory. Never globally
alias anonymous labels or identify named characters.

The interpreted output has a separate source_interpretation ledger retaining
native rows and identity, selected source digest, explicit decisions and evidence
references. The native_dialogue header continues to describe the original native
observations, not the interpreted count. The original recording.contract.json
is the input for continuation; interpreted canonical/translated documents are
downstream artifacts, not new native recognition checkpoints. The renderer
carries original native interval and effective interval separately. Raw source
transcript preserves native rows. Changed occurrence geometry/wording/speakers
changes the existing downstream connected-unit/context identities; unaffected
Riva per-occurrence requests can reuse valid cache keys, while global review
context changes invalidate dependent review decisions. Offline rerender checks
the interpretation digest without accessing media or models. Viewing-validation
overlays cannot rewrite an evidence-bound interpreted contract.

Source acquisition caches live under the job's source-recovery directory.
Identity binds exact native source, CPU activity, worker/adapter source,
checkpoint assets, interpreter/package identity and actual crop bytes. Reuse
matching successful observations; stale keys recompute, corrupt matching
receipts fail visibly. Resource-blocked or failed work is not accepted as a
successful empty source result. An authenticated supplementary worker receipt
at its exact generation cap is explicitly rejected_capacity, with no lexical
salvage and no proof of silence. The raw generation, exact accounting and
rejected-crop acquisition status remain durable; the primary request still
fails on exhaustion. Missing or invalid accounting and infrastructure,
identity or device failures remain hard failures. Ordinary MOSS crops use the existing
per-crop managed acquisition; this preserves the accepted native worker and
avoids a speculative new persistent GPU lifecycle.

## Selective caption observations during contextual review

For an ordinary caption-focused evidence nomination, the existing visual
provider distributes the configured frame budget within the nominated
occurrence, including a near-onset seek. This replaces the two exterior
anchors used by the older caption sampling policy. Scene, speech-activity,
interaction and other text sampling retain their existing geometry.
Requested seeks are not measured frame PTS or speech timings. No additional
vision calls, mandatory caption availability, full-recording scan,
source rewrite, independent acoustic pass or additional English review
round is introduced. Existing evidence association, literal/scene
distinction, conflict and uncertainty handling remain authoritative.
Provider identity is advanced to adaptive-media-observations/v5 so
incompatible review progress is not reused.

Issue #37 experiments in earlier lexical nomination, whole-occurrence
admission and post-review localized canonical source feedback are not
promoted. The established acoustic recovery operations remain unchanged;
the observed lexical discrepancies and suspected coverage gaps may remain
unresolved. Contextual evidence may improve selected English without
rewriting the native source or dedicated primary MT. Evidence modality
selection, semantic roles, evidence weighting and terminology consistency
are successor #38 work. See the current issue qualification record for
scoped evidence and residuals; historical candidates remain in Git history.

## Native semantic selection

The source-first proposal, supplementary reconsideration and existing
comparative decision share proposition/evidence guidance: preserve
conditional scope, polarity, modality, agency and referents rather than
surface wording; voice attribution is not grammatical subject or actor
proof. The comparator judges the exact primary and candidate allocation,
not a third translation. Occurrence-admissible literal alternatives are
projected separately from actual proposal citations, including uncited
alternatives in the same acquisition unit. They do not create source
corrections or retroactive citations. Relevant same-batch term hypotheses
survive bounded comparison subset/recovery as context-only records,
never as accepted interpretations. Existing exact-anchor admission and
selected-only discourse ledger remain authoritative. Routing favors a
discriminating modality, including captions for lexical alternatives
when plausible. No additional model pass, output schema obligation,
acquisition budget, source-admission path or persistent glossary is
introduced. Native review policy v22 invalidates incompatible older review
progress; current compatible resume remains supported. The v19 supplementary
recovery remains unchanged: one existing keyed supplementary
recovery attempt after genuine native max_tokens exhaustion. A complete
connected allocation must pass the same parser, exact per-row caption
citation and comparative selection checks. No partial JSON salvage,
additional acquisition or higher token ceiling. Failed recovery preserves
primary MT and remains explicitly deferred; same-version compatible retry
and completed-work reuse remain supported. The reserved
caption-only question is admitted only with visual/caption focus; a
copied reserved sentence with another focus or appended instructions
is rejected through the existing bounded proposal recovery. Generic
mixed scene/text questions remain distinct. This is a protocol
invariant, not arbitrary natural-language intent recognition. Explicit
magnitudes and meaningful components of terms must survive semantic
selection; nearby pronouns do not alone establish an omitted actor. Semantic benefit
must be measured from matched outcomes, not inferred from prompts.

Issue #41 evaluated two nomination experiments. v20 changed initial
guidance and was rejected after material losses; v21 retained initial
guidance but added a separate source-only screen, which recovered no
material miss and introduced unnecessary acquisitions. Neither mechanism
is retained. v22 retains v19 semantic behavior and the demonstrated
deterministic feasibility correction only: confirmed admitted no-video
context excludes visual nominations in the initial and keyed response
schema, parser and retained progress admission. Unknown availability
retains existing provider checks, and acoustic and none remain available.
No extra inference, acquisition budget, provider, source or renderer
change. The material lexical nomination variability remains unresolved.
See #41 acceptance evidence for qualification; no assertion of improved
lexical reliability.

## Private resource bindings

Extend a private COPY of the accepted host model-resource JSON, preserving
all existing roles/resources and API-key indirection. Use actual installed
paths, not these examples. No production config edit in this campaign.

    roles.source_overlap = "overlap_cpu"
    resources.overlap_cpu = {"adapter":"pyannote_powerset","model":"pyannote/speaker-diarization-community-1","checkpoint_path":"ABSOLUTE_LOCAL_SEGMENTATION_CHECKPOINT_FILE","worker_python":"ABSOLUTE_PYANNOTE_VENV_PYTHON","device":"cpu"}
    roles.source_challenger = "challenger_cpu"
    resources.challenger_cpu = {"adapter":"whisper_challenger","model":"local faster-whisper-large-v3-turbo","checkpoint_path":"ABSOLUTE_LOCAL_CT2_SNAPSHOT_DIRECTORY","worker_python":"ABSOLUTE_CHALLENGER_VENV_PYTHON","device":"cpu"}
    roles.source_voice = "voice_cpu"
    resources.voice_cpu = {"adapter":"wespeaker_embedding","model":"local community-1 WeSpeaker","checkpoint_path":"ABSOLUTE_LOCAL_EMBEDDING_CHECKPOINT_FILE","worker_python":"ABSOLUTE_PYANNOTE_VENV_PYTHON","device":"cpu"}

Keep the already-admitted speech_activity and asr bindings. The first two
additional roles are necessary for automatic recovery; voice is optional.
Authenticate actual checkpoint files (not a remote model ID or an entire
pipeline name) in the existing community-1 snapshot and actual interpreter
imports. Pyannote raw powerset inference explicitly uses skip_conversion=True
and skip_aggregation=True; collapse class mappings to overlap probability before
combining the sliding chunks. The model-specific real API remains host-qualified,
not assumed from a successful import. The earlier installed pyannote.audio 4.0.7
and CTranslate2 Whisper Turbo CPU paths are the selected first candidates.

## Consolidated local-agent qualification

Use the exact kickoff target, no new PR or issue. Read AGENTS.md and the prior
SOURCE_RECOVERY_EVALUATION.md for admitted private case inventory and oracle
constraints. Work in clean isolated candidate worktree, owner checkout/live
Studio unchanged. Use existing owner orchestration and Studio interpreters with
PYTHONPATH=src:.; verify imports resolve to the candidate. Read remote exact refs
before and after. No downloaded model weights or changes to /workspace/pyannote,
its venv, existing model resources, jobs, user services or host-global config.

### A. CPU first

    PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" tests/test_source_recovery.py tests/test_source_recovery_evaluation.py tests/test_source_assessment.py tests/test_moss_recording.py tests/test_model_resources.py tests/test_connected_units.py tests/test_offline_rerender.py
    PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" --ignore=tests/test_studio_api.py --ignore=tests/test_studio_export_api.py
    PYTHONPATH=src:. "$STUDIO_PY" -m pytest -m "not gpu" tests/test_studio_api.py tests/test_studio_export_api.py

Use actual authenticated interpreters (.venv/bin/python and .venv-studio/bin/python
on the owner workspace unless verified otherwise). Keep logs/exit codes/test
selection, compile changed Python modules and git diff --check. No GPU or
provider calls during CPU suites. Do not weaken or bypass tests. No need for
frontend rebuild when no web frontend changes.

### B. Real configured source interpretation on both recordings

Use admitted HOB S02E12 and AWE EP186 original media hashes, original native
recording contracts and baseline inputs. Earlier HOB/AWE stage trace established
membership, not semantic accuracy. Archive and original frozen plans:
qualification handback d23da2d, SHA256
88a9cccdb98d74b16afe3f9a4f5d0012946257fd88b3a2ed3cac07b576ce51a0.
Reauthenticate before reusing. Do not run a fresh full native MOSS recording.
Do not use embedded English subtitles in the runtime, prompt, model request,
scheduler, cache or output-selection code. Evaluation-only target references
remain private and separate after candidate freeze.

Run the ordinary configured pipeline against both retained native contracts,
each in a distinct private output directory (reuse compatible prior Riva cache
only by copying its exact bytes and recording input identity):

    PYTHONPATH=src:. "$PY" -m nvidia_transcribe.cli generate-subtitles "$MEDIA" \
      --recording-contract "$RECORDING" --output-dir "$OUT" \
      --model-resources "$PRIVATE_RESOURCES" --source-quality auto \
      --source-language zh --target-language en --translator riva \
      --translation-review off --formats srt,ass

Use actual source audio selection recorded in the contract; no new source
refinement or validation overlay. Preserve actual source-quality report,
canonical/refined/translated contracts, original native identity, input/config
digests, CPU detector/ASR/voice and selected MOSS raw/case receipts, acquisition
budget/deferred reasons, and emitted bytes/lineage. Independently compare
native unchanged rows, admitted changes and original observations; trace every
new/corrected ID through downstream MT and both formats. Report scheduler
coverage for the original case matrix including material missed nominations,
false additions and duplicates, and compare source/English meaning where
source evidence supports it. An omitted candidate outside the selected budget
is unresolved, not an automatic false negative of the recognizer. Report
actual cost and device/lifecycle state. No forced exact matching to reference
subtitles. No universal recall or attribution claim.

Require ordinary same-version continuation with unchanged selected source,
native bytes, substantive translated output and rendered bytes; prove no new
CPU model inference or MOSS inference by cache receipts/observed worker calls
and zero new Riva requests when compatible. Decoder/identity checks are not
inference. Offline rerender without media must be byte-reproducible for fixed
config with no acquisition. Exercise auto without new role bindings and audio-only
or media-unavailable contract fallback using bounded controls.

Perform one short ordinary configured candidate pipeline with review enabled,
using a source-only actual Mandarin excerpt with an actual useful changed-source
case if possible. Use the existing managed Riva + NInfer contextual review route
and candidate config, no live Studio restart. Verify complete selected English,
connected allocation ownership, actual source/interpretation timing and speaker
consumption, no stale review cache use, and both rendered exports. If feasible
use an isolated Studio service with private roots/config/port; otherwise public
CLI plus Studio deterministic tests, leaving merged-main Studio activation
for the later gate. Do not regenerate whole episodes with current review for
this child solely to duplicate the final #29 gate.

### C. Bounded speech-separation feasibility (explicit experimental route)

Use the local cached alibabasglab/MossFormer2_SS_16K checkpoint only if all actual
assets and installed ClearVoice architecture/runtime are authenticated. The
staged runner strictly loads local weights, bypasses the upstream convenience
loader's implicit download/partial-load behavior, retains two sample-count-
matched streams and does not individually amplify a near-silent stem.
No code path admits separated hypotheses to production in this package.

Use an existing compatible dedicated interpreter if available. If absent, a
bounded isolated evaluation-only venv using an authenticated installed/cached
or pinned upstream ClearVoice package is authorized, provided no new model
weights, changes to existing runtimes or broad dependency upgrades are needed.
Record actual installed version/source and dependency resolution. If not
feasible, return a concrete loader/interface/asset blocker and continue all
other qualification; no speculative alternative-model campaign.

Choose 1..4 frozen windows per recording per invocation, at most 24s each and
60s total: prioritize the HOB four-line plot reveal (hob_sec_05), an earlier
difficult overlap candidate and ordinary/music/echo negatives. AWE should
include a useful positive or short-speech candidate and ordinary/no-overlap
negative; do not claim an unverified AWE overlap. Select from frozen case IDs.
Use prior mixed MOSS crop outputs only with exact PCM, resource and case
binding; otherwise use the existing evaluate_source_recovery.py probe
--case ID route for the small missing comparator set. Do not re-run all prior
mixed cases. Preserve each selected plan hash.

    PYTHONPATH=src:. "$PY" scripts/qualify_source_separation.py \
      --source-root "$WORKTREE" --expected-commit "$TARGET" \
      --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --recording "$RECORDING" \
      --media "$MEDIA" --model-resources "$PRIVATE_RESOURCES" \
      --separation-python "$SEPARATION_PY" --checkpoint "$LOCAL_SEPARATOR_SNAPSHOT" \
      --output-dir "$PRIVATE_SEPARATION_OUT" --device cpu \
      --case "$CASE1" --case "$CASE2"

Additional repeated --case values are supported within the bounds. For a
material CPU cost/capacity problem, a separate explicitly selected cuda:0
trial is permitted under the ordinary ModelLifecycle.worker GPU lease; no
unrelated eviction, no unadmitted fallback, use a distinct output directory.
The worker loads once for selected cases, MOSS runs on separated stems only
after the separator exits/releases its GPU lease. Both recognition models on
a separated stem share its transform; this is not independent proof of speech.
A stem's index is crop-local, not a recording speaker. Exact sample count is
not proof that the acoustic onset is preserved. Inspect source-only speech
presence, lexical correspondence, duplication/bleed, false additions on
negative controls, clock/latency, and resource costs. Return candidate utility
and a recommendation whether the separate production admission path is justified,
not automatic acceptance. Prior media/weights untouched.

### D. Completion and evidence

Allowed edits: bounded mechanically safe formatter/import/whitespace repair in
candidate worktree only; inspect complete diff, rerun tests, return patch privately.
Do not change substantive admission, scheduler, thresholds, source or cache
semantics, validation, dependency contracts or other code to make qualification
pass. Report concrete actual failures and native logs. Resolve routine host
config/invocation and within-scope retry autonomously; continue unaffected
cases when an optional model fails. No source push, PR, deployment, merge or
issue mutation. Keep owner state and existing jobs/services intact.

Return one verified private tar.gz manifest/checksum archive with exact target
commit/tree, remote refs, imports, all test logs, actual configured role/model/
worker identities (no secret values), source baseline and selected row digests,
representative bounded original and changed rows and complete decision ledger,
actual source-acquisition receipts and raw selected generations, detector
output/voice evidence, before/after occurrence and render inventory, cue lineage,
review/continuation/offline replay evidence, separation binding/receipt and
bounded observations/controls, cost and resource restoration. Include exact
commands and actual stderr/failures. Exclude full media/full PCM, weights, venvs,
full English reference dumps, credentials, unrelated logs. Private bounded
audio/frame samples only if materially necessary; retain outside GitHub.
Separate independently observed facts from interpretation and uncertainty.
Use NUL-safe names, manifest path/size/SHA256 checks and archive hash.

Handback: PASS_FOR_CENTRAL_REVIEW | PARTIAL_QUALIFICATION | BLOCKED | STALE;
exact head/tree and remote readback; test results; required source positives,
negatives, nomination misses, per-class recovery/false additions/duplicates/
uncertainties; timing and speaker dispositions; source/MT/review/render
compatibility; actual replay; separation feasible/useful/infeasible/unavailable
with evidence; resource restoration; remaining blockers. PASS requires meaningful
actual supported source improvements without observed material regressions,
not perfect recall. If separation or speaker evidence fails to establish
usefulness, classify that component explicitly; do not claim #32 closure.
No PR or deployment in this qualification. Central independently adjudicates
all evidence and any successor changes on the same branch.

COMMAND_SHAPE_FRICTION:
  encountered: yes|no
  events:
    - scenario: short task scenario key
      requested_shape: sanitized bounded submitted invocation
      effective_shape: actual shape|same-as-requested|unknown
      rewrite_provenance: none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown
      event_kind: pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other
      execution_effect: not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown
      correction_or_annotation: decisive bounded evidence
      replacement_shape: corrected requested/effective shape|none
      recipe_reference: GHDEV-10 key|none
      resource_reference: recovery resource|none
      contract_conflict: yes|no|uncertain
      durable_gap_candidate: yes|no|uncertain
  omitted_sensitive_values: yes|no
COMMANDS_MATCH_HANDOFF: yes|no

Return directly to Central in chat, not only in a file. Use events: [] when none.

## Selective progressive contrasts and explicit complete review allocations (#53 experimental candidate)

Immutable native source, primary MT, existing recovery and the complete
bilingual recording context remain authoritative. The preceding unrestricted
selected-English overlay failed natural semantic qualification; the candidate
retains authenticated progressive snapshot machinery but replaces whole-cue
projection with target-linked translation contrasts. Only actually corrected,
locally finalizable decisions can supply a contrast. Use exact repeated
source spans (with offsets in both occurrences) plus an existing validated
term nomination, or a bounded localized edit in the actual primary/selected
English. Multiple-edit cues require a unique localized contrast with an
additional exact target-primary surface match. These are relevance links,
not proven bilingual alignments, sense identity, grammatical facts or
independent corroboration. If no usable link or byte allowance exists,
abstain from projection, retain the immutable full/bounded source+primary
context, and report coverage. Source grammar and evidence prevail over
prior selection. Previously admitted batch snapshots remain immutable on
continuation; cited selection changes/missing dependencies fail closed.
New policy identity distinguishes previous experiments; no silent migration.
Normal review order remains chronological. No mandatory new call.

The previously investigated punctuation-only, same-speaker, consecutive
two-occurrence review-only nomination is restored after primary MT, without
changing the existing joint-Riva path or other protected geometry/source
constraints. It is an interpretation opportunity, not acoustic/turn
authority or joint MT. For a changed review-only pair the actual comparator
receives every complete feasible allocation of its existing primary and
proposed strings (00,01,10,11). Each exact ordered allocation is verified
against the canonical constituent rows and keyed owner before inference
and during continuation. The raw categorical choice and selected complete
allocation remain distinct from derived per-member decisions. A retained
primary member has explicit status; a nonselected erroneous proposal
does not trigger a selected-member veto. All selected changes still pass
existing polarity, uncertainty and complete-allocation guards. If any
selected member fails, the entire affected allocation rolls back, not an
unevaluated hybrid. Selected review-only groups have passage_adjudicated
status, never the old jointly_adjudicated display merge/redistribution
privileges. Offline validation rechecks exact allocation receipts. Ordinary
singletons and existing Riva candidates retain binary #52 selection.
The centered presentation remains scoped to atomic owners.

Per-owner response schema values are independent objects. The current
comparison schema and repaired historical assessed diagnostic schemas
must pass a local closed-object/enum preflight (not a general provider
compatibility guarantee). Structured-assessment rehabilitation is a
diagnostic completion of four previously ungenerated factorial cells,
not a production requirement. The preceding invalid requests and all
valid historical cells remain in exact history. Current qualification
runner replaces the previous campaign, whose handoff is archived at
8d76337e4b6748b7c45db69128a13cda5ed5c7ab. No generalized scheduling,
automatic lexical alignment, acoustic acquisition, global glossary or
reference-based source rewrite. Promotion depends on actual representative
semantic utility, no new material regression, current exact-head verification
and bounded ordinary path. Partial component dispositions are independent.

# Issue #38 Slice 2 — corrective consolidation and final qualification

## Authority and scope

Current deployed main: 7875a5f1bfa80d5587b05c2f772ecbea29963cd9, tree 6acb5b4a8c7a876f502a93745ef10d81c82d1aa5.
Prior assessed candidate (v17): 0b4978215fb5b66f16e2b3624fcdcfa3bba8df37,
tree 332279a381f814be803314d853e764f67c3dd2e9. Its private archive SHA256
f4458bb89a11bf5992c70d9d6d5b88f96be6dc575194e5cb4d8044266c01d7a4.
Central accepted deterministic execution and material semantic gains, but
withheld integrated promotion. This handoff supersedes Slice 1 execution;
do not execute the historical handoff again. Final candidate SHA/tree,
handoff/driver blobs are in the kickoff. Issue #38 open, #37 closed,
parent #36 open; no PR exists. Use current authoritative refs.

LOCAL_AGENT_PRIMARY=build
REPOSITORY_VERIFY_AUTHORITY=local-verify
SEMANTIC_REVIEW_AUTHORITY=central-owned
LOCAL_HOST_VALIDATION=required
MECHANICAL_REMEDIATION=allowed
SEMANTIC_REMEDIATION=forbidden
REMOTE_UPDATE=allowed
SOURCE_REMOTE_UPDATE=allowed (bounded mechanical lane only)
EVIDENCE_REMOTE_UPDATE=forbidden
EVIDENCE_ROOT=none
EVIDENCE_PACKET_REQUIRED=yes
PR_CREATION=forbidden
MERGE=forbidden
DEPLOYMENT=forbidden
ISSUE_CLOSURE=forbidden

Central has staged all substantive code and tests. This is one corrective
qualification campaign, not another architecture exercise. Retain v17's
shared semantic guidance, available-caption projection and context-only
term transport. Native policy v18 = mt_postedit_v18_bound_caption_semantics.
The reserved CAPTION_QUESTION now requires visual/caption in BOTH
directions at proposal and provider admission, including a copied reserved
sentence with trailing instructions or case/spacing variation in another
focus. Caption focus still requires the exact canonical question. Invalid
requests enter existing keyed recovery/atomic subdivision; persist failed
raw proposal attempts without admitting entries; no silent rewriting or
new classifier. Distinct generic mixed scene/text questions remain valid.
This is a narrow protocol guard, not a guarantee of arbitrary paraphrase
recognition. Visual provider stays v5: valid observation geometry,
association, cache key and resource handling unchanged. Native v18
signature invalidates v16/v17 review progress. Explicit magnitudes/units
and meaningful term components, actor/patient/addressee continuity and
literal evidence weighting strengthened. No automatic numerals or pronoun
rules, episode-specific code, new inference stage or global token/budget
increase. Audit driver retains unadmitted proposal attempts and supports
public checkpoint audit with hashed input identity. No model-backed
behavior claimed until qualified.

Failures to address: AWE 00058 caption-only question emitted with text
focus (missed opening caption); public 81.9s video lost previously
corroborated lexical interpretation at 34.050–35.250s (mechanism not yet
established; inspect actual v17 and v18 receipts); AWE 00112 magnitude
loss; AWE 00204 output exhaustion; HOB 00389 unresolved actor; Japanese
baseline blocked by managed_resource_busy. Preserve successful conditional,
idiomatic, role and term improvements. No #37 source-recovery reopening,
full episode recognition, #39 display work, broad lifecycle campaign,
model upgrades, permanent extra review or new resource configuration.

## 1. Authenticate and materialize

Owner /workspace/nvidia-transcribe; read candidate AGENTS.md and resource/
lifecycle docs. Use actual live harness capabilities; never bypass guards.
Serena for scoped semantic inspection/diagnostics, Probe supplemental,
RTK for routine output, rtk proxy for exact native refs/hashes/diffs/exits
as needed by hook. OpenViking for bounded durable context only, not
mutable source/runtime/evidence authority. Actual native tools for Git,
systemd, GPU, local files. No secrets in receipts.

    rtk proxy git remote get-url origin
    rtk proxy git ls-remote origin refs/heads/main refs/heads/issue/38
    rtk proxy git fetch --no-tags --refmap= origin refs/heads/issue/38
    rtk proxy git rev-parse FETCH_HEAD
    rtk proxy git rev-parse <CANDIDATE_SHA>^{tree}
    rtk proxy git rev-parse <CANDIDATE_SHA>:docs/source-reconstruction/ISSUE_38_SLICE_2_HANDOFF.md
    rtk proxy git show <CANDIDATE_SHA>:docs/source-reconstruction/ISSUE_38_SLICE_2_HANDOFF.md
    rtk proxy git fetch --no-tags --refmap= origin refs/heads/main
    rtk proxy git rev-parse FETCH_HEAD

Check owner exact main, tracked clean; preserve untracked/ignored files.
Create unique private ignored scratch:
    OWNER=/workspace/nvidia-transcribe
    ROOT=$(mktemp -d "$OWNER/outputs/issue38-slice2.XXXXXXXX")
    BASE="$ROOT/base"
    CAND="$ROOT/candidate"
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    rtk proxy git worktree add --detach "$BASE" 7875a5f1bfa80d5587b05c2f772ecbea29963cd9
    rtk proxy git worktree add --detach "$CAND" <CANDIDATE_SHA>
Use actual shell variables and literal candidate SHA from kickoff; record
actual workdir for every command. Verify candidate tree, handoff/driver
blob, exact diff vs main AND vs Slice 1. Production net delta:
translation_review.py, recording_context.py, review_execution.py,
caption_context.py, review_evidence.py. Slice 2 production changes only
translation_review.py, caption_context.py, review_evidence.py. Confirm
provider v5 and unchanged visual_seeks/_visual/_acoustic and cache identity
behavior for valid requests, ASR, source_recovery*, translation.py,
subtitle_pipeline.py, connected_units.py, resource_lifecycle.py, CLI,
Studio, renderer all byte-identical to control where not in net delta.
No owner switch/reset/clean/stash or deployment. Capture existing Studio
invocation, health, job inventory/receipt hashes, private config hashes,
owned service/lock/GPU identities before any host execution.

## 2. Deterministic Verify

Confirm current absence of equivalent trusted exact-head Actions or use
applicable existing trusted gate; do not change workflow authority.
From CAND with actual isolated imports:
    rtk proxy env PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" tests/test_recording_review.py tests/test_semantic_evaluation.py tests/test_translation_review.py tests/test_deferred_review.py tests/test_connected_units.py tests/test_issue14_speaker_review_guards.py tests/test_offline_rerender.py
    rtk proxy env PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" --ignore=tests/test_studio_api.py --ignore=tests/test_studio_export_api.py
    rtk proxy env PYTHONPATH=src:. "$STUDIO_PY" -m pytest -m "not gpu" tests/test_studio_api.py tests/test_studio_export_api.py
    rtk proxy env PYTHONPATH=src:. "$PY" -m py_compile src/nvidia_transcribe/translation_review.py src/nvidia_transcribe/caption_context.py src/nvidia_transcribe/review_evidence.py src/nvidia_transcribe/recording_context.py src/nvidia_transcribe/review_execution.py scripts/evaluate_semantic_review.py tests/test_recording_review.py tests/test_semantic_evaluation.py
    rtk proxy git diff --check 7875a5f1bfa80d5587b05c2f772ecbea29963cd9 HEAD

New invariants: reserved caption question cannot reach wrong provider
focus, exact canonical focus remains valid, mixed generic text preserved,
real keyed proposal recovery admits only valid request, persistent
invalidity preserves primary without inference acquisition; v16/v17
progress invalidation and compatible v18 reuse; terminal exhausted raw
request preserved without admitted entries and retryable; public audit
hash binding and failed-entry visibility. Existing regressions including
caption geometry, observation authority, selected-only terms, connected
ownership, source/MT preservation, resume and offline remain requirements.
No test-count target. All tests actual exact candidate.

Routine host discovery, command/path/import, metadata-only path technique
from Slice 1, resource admission, safe scratch and transient recovery
authorized. Mechanical lane only safe canonical static-gate fixes with
provably unchanged semantics; no test weakening, prompt, schema,
assertion, validation, resource or source behavior edits. If needed,
consolidate one repair commit, inspect full diff, rerun cheap gates,
run live required Fresh-review/Verify child publication gates as
applicable (mechanical scope only, not full Central semantic review),
re-fetch exact main/issue head, non-force push existing branch once,
read back; bind all qualification to final exact SHA. Stale race stops.
If substantive defect, return precise minimal repro and actual failures;
continue unaffected safe gates, not local redesign. No new PR or branch.

## 3. Prior evidence and targeted inventory

Authenticate Slice 1 archive and actual frozen plan/source/primary/receipt
identities, prior #36 diagnostic SHA256
29190776f0ab63fc03f6fe8b88a4f5c55e809d520dd2cbbcb2798557c5a56a31,
#37 Slice 4 dd0655831b8273a39f100e3d7717350560a63534f584995cc385c1f88d548c6c,
#37 deployment 3cca40f959f5a058676bf7e41d70fc68780853bcb1f88d548c6c.
Use exact actual prior records, not summaries alone. Prior Slice 1 driver
and plans still usable as provenance; authenticate retained original
checkpoints at recorded host paths by their archived SHA256. Use new
audit command against old v16/v17 checkpoints to recover omitted failed
attempts/public request projections IF present; do not claim missing
last-batch attempts were recorded if absent. No new v17 inference
required. For v17 public video locate retained translated contract,
checkpoint and presentation by actual host evidence; audit before new
work; if unavailable record gap and diagnose actual v18 flow directly.
Capture NInfer binary/build/model/worker identities and resource config,
same settings as admitted previous arms if possible. Last binary SHA
3ab032ff5881091634f234f2400ed95708410d06484ebf67984693f63ad2b4ce.
Do not restore historical binary or change model. If different, explain
equivalence limitations and use same current runtime for decisive new
paired arms.

Freeze ~10–12 complete connected groups, sufficient to cover known
regressions and selected positive/negative controls; not a rigid cap.
AWE mandatory: 00058, 00112–00114 complete allocation, 00199,
00204, 00206; positive rechecks 00107 and 00155, plus 00062 or
other prior correct association control. Add 00181 or 00075 if needed
for representative role/idiom coverage. HOB: 00388–00390 complete
allocation; 00085 and 00131 plus 00094 if needed to preserve actual
term context, and either 00056/00057 conditional or 00150/00151
correct captionless control. This may exceed the planning range by a
few groups; prioritize complete allocations and relevant context,
not artificially small batches. Freeze before any v18 output. Record
all previous cases and criterion-level prior-evidence disposition.
Inputs must equal authenticated Slice 1 plans/retained contracts
(AWE 223 selected, HOB 425 selected from 422 native plus admitted
recovery). Use original exact selected-source/primary MT/connected
allocation/presentation inputs. No fresh episode-wide inference.
Do not count model-only hypotheses as ground truth. Preserve positive
examples and actual source frame evidence, correct/unresolved controls,
scope/term/role rationale outside inference prompts. No gold strings
or extra instructions in model requests.

## 4. Bounded semantic qualification

Use final candidate driver (exact blob) from both worktrees, with actual
arm imports from that worktree (cd ARM_ROOT first, PYTHONPATH=src:.;
append authenticated metadata-only directory if necessary, no source
shadowing or fake metadata). Actual flags:
    rtk proxy env PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_semantic_review.py" freeze --baseline "$TRANSLATED" --baseline-sha256 "$TRANSLATED_SHA" --media-sha256 "$MEDIA_SHA" --presentation "$PRESENTATION" --plan "$PLAN" --context-max-bytes 160000 --evidence-budget 3 --visual-max-frames 6 --visual-thinking-budget 1024 --explicit-only --include "$ID1" --include "$ID2"

Use all chosen includes and any frozen reserve windows; exact same glossary,
resource and controls. Verify plan hash and actual complete groups.
    rtk proxy env PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_semantic_review.py" run --baseline "$TRANSLATED" --presentation "$PRESENTATION" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --media "$MEDIA" --source-root "$ARM_ROOT" --expected-commit "$ARM_SHA" --model-resources "$RES" --output-dir "$ARM_OUT" --policy "$ARM_POLICY" --expected-native-prompt-version "$PROMPT_VERSION" --request-audit

Use candidate policy v18; base matched-baseline v16
mt_postedit_v16_structured_discourse_caption_contrast. Same v3 schema,
same v5 valid provider geometry. Fresh candidate output, no v17 review
reuse. Prior v16 and v17 receipts suffice as comparison on the same
source and controls where actual request ownership/context is comparable.
Do not call an altered selective inventory/ledger snapshot an exact
matched prompt; compare actual payloads and document differences.
If prior baseline lacked completion or changed geometry/ledger materially
affects a decisive conclusion, execute a bounded fresh v16 arm on SAME
subset with identical settings. Prior AWE 00107/00181 v16 exhausted;
one ordinary compatible retry of actual failed v16 output on same plan
allowed if retained checkpoint authentic, or targeted fresh matched arm;
do not rerun all completed baseline work. One compatible retry of
v18 genuinely failed/deferred allocations allowed; preserve initial
failure audit and final outcome, no best-of-N or higher token budget.
If retry still fails classify unresolved/partial; do not manufacture pass.
No repeated runs solely to get desired stochastic English.

Compare actual initial proposal, evidence request/reason and focus,
supplement, comparator payload/reason and exact selection across complete
owned groups. Check new invalid focus guard actually prevents malformed
reserved questions; if no natural nomination do not force one. For
AWE 00058 compare literal evidence and acquisition geometry, whether
previous supported directive is preserved. For 00112–00114 check explicit
magnitude and complete modifier relation. For 00199/00204/00206 preserve
material faction, openness and meaning where supported. For 00107
distinguish correct conditional selection from baseline exhaustion;
do not claim same-proposal false rejection if actual baseline did not
receive proposal. For HOB agency, do not invent actor to satisfy case;
plausible ambiguity is not verified error. For recurring terms compare
actual same/other-batch ledger projection, senses and exact anchors; do
not attribute gain to context_only if not exercised. If natural requests
never exercise uncited/context_only projection, deterministic evidence
is valid structural coverage; empirical contribution remains unisolated.
Retain gains only with actual evidence, not model's self-justification.
Record improved/equivalent/worse/unresolved by complete group, correct
controls, material gains/losses, unsupported assertions, evidence
association, real cost/tokens/calls, retries. Do not require perfect
translation of genuinely ambiguous dialogue.

## 5. Independent control, narrow resource diagnosis and public workflow

Use existing Japanese 30s audio-only (prior independently selected
control, now development-exposed) media SHA256
005c1fe524d716af96331dceab0877423dd2df011ef28e7a01a3367872248e7e,
native SHA256 8ad6ccf99852e23b5a8e910c24cd935f474c04560ba233c6dbf94036b5f620d4.
10 events, ja. Preserve actual source and MT common input. Complete
missing ordinary v16 baseline and fresh v18 candidate with same
admitted resources/settings, actual audio stream. No fresh ASR needed.
Capture actual checkpoint/translated contract/decision audit both arms.
Pay attention to role inversion at 00006 and ordinary correct/tense/
condition controls. Do not infer intended actor solely from speaker label.
Baseline contention last time was managed_resource_busy during requested
acoustic switch. Before execution verify exclusive lock available,
actual owned service state, no other live clients and actual endpoint/
unit/process identity. If busy recurs, capture actual error/stage,
invocation, native ss established connection/process evidence at actual
port, lock state and GPU state; never bypass ownership checks or stop
another user's clients. Inspect actual lifecycle/source, allow ordinary
short client drain and one safe retry; only recover verified idle
campaign-owned service via applicable existing safe ownership/lock
procedure. No production lifecycle code or config changes; no forced
stop of live/unowned workload. If ordinary baseline still blocked,
preserve that outcome and, if safe, run same bounded Japanese text-only
review in BOTH arms (--review-evidence off) to compare semantic behavior
under explicitly distinct matched acquisition-disabled conditions.
This is not ordinary baseline completion. Retain Slice 1 Mandarin 24s
paired captionless receipts as supporting evidence; if Japanese ordinary
comparison incomplete or material independent control gap remains, one
candidate 24s run (or necessary paired arm if receipts noncomparable)
authorized using existing native/media:
211ad8bbb9ffbe0cd7d2adf4641595f0c1d5e9b35961f01925707194a764446e,
4b8ae6c285095428dc9c7bbbaca257a06421544a0d8af480a2d4d7a5f6ed46cf.
No corpus search/new model campaign.

Run one ordinary candidate 81.9s video using retained native contract:
media da83ca52041f4a31dc6fba5047d19152aae8eb5bfcfadde0f4a8e1e83f8a1edf,
native 985c9e217fa426bd08760bb68869f07d9330b9e23f842855694186ce59398b6a.
Compare to accepted #37 deployment and Slice 1 v17 public receipts.
Use actual matching language/stream/resource/glossary/render settings:
    rtk proxy env PYTHONPATH=src:. "$PY" -m nvidia_transcribe.cli generate-subtitles "$MEDIA" --recording-contract "$REC" --output-dir "$PUBLIC_OUT" --model-resources "$RES" --source-quality auto --source-language "$LANG" --target-language en --translator riva --translation-review balanced --review-evidence auto --formats srt,ass --audio-stream "$STREAM"

From actual arm root. Reuse authenticated compatible source/MT artifacts
only through ordinary admission; prior source-recovery copy failure
is not authority to bypass validation. Fresh clean short job if needed.
No old v16/v17 review progress. Collect actual native and interpreted
source/primary/selection ledger projections, review-summary and real
request audit (see next paragraph), all material supplementary receipts
and frame associations. Specifically compare the 34.050–35.250s
occurrence and its adjacent dialogue to accepted #37 literal observation;
must not lose previously supported lexical meaning merely for a fluent
guess. If failure persists, identify actual nomination/acquisition/
supplement/comparator cause, not speculative diagnosis. Retain actual
source-only frames where lawful/private and necessary for Central.
Do not force acquisition, exact gold output, or rerun until favorable.
If candidate is clearly harmful and expensive public repeat would not
clarify remaining blocker, report partial with evidence; otherwise
public qualification required.

Public checkpoint audit (no inference; actual hashes calculated before
execution, run from CAND with candidate driver):
    rtk proxy env PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_semantic_review.py" audit --checkpoint "$CP" --checkpoint-sha256 "$CP_SHA" --contract "$TC" --contract-sha256 "$TC_SHA" --output "$AUDIT"
CP=actual translation-review.checkpoint.json; TC=actual
translated.contract.json. For failed public job lacking translated
contract, use --include actual occurrence IDs from authenticated input/
retained attempted target IDs; no --contract without digest. Never
fabricate missing entries. Audit old checkpoints when available and
fresh actual v18/v16 public jobs. Capture actual attempt/status,
projection, full checkpoint digest, input/contract hash and native
receipt. Use actual utterances/native_dialogue/source_interpretation
counts, not stale summary projection fields. Distinguish failed attempts
from admitted entries. Full checkpoint retained host-side, not published.

Complete same-version compatible replay once for candidate public job;
actual observed review/MT/cache/provider inference counts and native
trace of worker execution. One stable replay if presentation binding
legitimately changes; no new model inference expected on complete
compatible work. Primary-only behavior may reuse authenticated Slice 1
identical unaffected path and deterministic off tests; no repeat of
expensive primary-only processing merely for identical evidence. If
necessary because actual source/MT binding differs, run one bounded
candidate review/evidence off on same input. Offline rerender of complete
translated.contract.json AND presentation.observations.json, no media,
same stem/render settings. Trace execve/connect with strace; legitimate
ldconfig allowed; no model/media subprocess or network, exact byte SRT/
ASS equality. No blanket audit hook banning all local subprocesses.
Actual unchanged rendering authority not proof of semantic quality.
Studio CPU tests required; live Studio deployment not authorized.

## 6. Terminal qualification and cleanup

Return one terminal outcome:
RESULT=PASS_FOR_CENTRAL_REVIEW | CANDIDATE_NOT_PROMISING |
PARTIAL_QUALIFICATION | BLOCKED | STALE

PASS means deterministic gates, source/primary/ownership preservation,
material net semantic gain across representative retained/rechecked cases
and independent controls, no new material unsupported role/fact/quantity
or loss of previously supported correct meaning attributable to candidate,
ordinary public v18 workflow and actual decision receipts, compatible
resume, offline rerender, acceptable cost and cleanup. No requirement
for perfect resolution of ambiguous cases; document residuals. If a
material regression persists or key evidence cannot be supplied, do not
label PASS merely because tests/CLI complete. Report component-level
retain/reject/inconclusive and exact blocker. Central alone adjudicates
promotion. No third model-backed campaign, new PR, merge, deploy or close.

Verify owner HEAD/clean tracked and private config hashes unchanged,
same Studio invocation/health and all existing job receipt hashes/states,
owned model service idle/inactive as expected, cooperative lock
reacquisition via actual safe mechanism, unrelated workloads/models
unchanged. Do not touch /workspace/pyannote. Release only owned
resources. Archive bounded evidence, retain full checkpoints/private
input provenance at known host paths, remove disposable worktrees and
only campaign-created temporary artifacts not needed for review. Report
retained scratch honestly, not claim removed when receipts retained.

Private archive $OWNER/outputs/handbacks/issue38-slice2-<UTC>.tar.gz:
safe relative regular files, exact membership sizes and digests,
manifest.json, SHA256SUMS, archive SHA256/size/member count. Return
actual operator attachment and conversation handback, not remote
evidence publication. No credentials, private full configs, full
original media/PCM, weights, unrelated jobs, full dialogue where bounded
projection adequate. Required matrix:
- identity.json, delta.txt, unchanged-inputs.json: main/Slice1/candidate
  refs, tree/blob/policy/actual imports, worker/runtime, mechanical
  publication if any, immutable source/MT provenance.
- verify.json, test-logs/: exact native commands, exits, actual tests.
- prior-evidence.json, inventory.json, plans/: authenticated old receipts
  and per-gate reuse/equivalence, frozen groups and controls.
- paired-cases.json, metrics.json, term-consistency.json, receipts/:
  actual arm input/results/review summaries and request-audit files;
  actual prior comparable projections, retained failure/exhaustion
  attempts, material source-only frames/observations where necessary,
  actual comparison ownership/term/cost/quality outcomes.
- controls.json, smoke.json, downstream/: Japanese ordinary and any
  explicitly separate text-only arms, contention diagnostics/recovery,
  Mandarin support, video actual native/selected/MT/decision evidence,
  old public audit if available, public SRT/ASS and hashes, continuation
  and offline traces; omitted gates with reasons.
- cleanup.json, report.md, friction.yaml, manifest.json, SHA256SUMS.
  Explicitly report same Studio invocation, prior jobs/configs, lock,
  owner and owned service, GPU/unrelated resources.

Canonical friction empty ledger:
    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"

For real friction:
    COMMAND_SHAPE_FRICTION:
      encountered: "yes"
      events:
        - scenario: "<scenario>"
          requested_shape: "<submitted command>"
          effective_shape: "<actual|same-as-requested|none|unknown>"
          rewrite_provenance: "<none|rtk_opencode_hook|other_harness_hook|unknown>"
          event_kind: "<pre_execution_rejection|execution_failure|successful_recovery|interface_discovery|guard_annotation|harness_rewrite>"
          execution_effect: "<not_executed|executed_succeeded|executed_failed|recovered_after_retry|unknown>"
          correction_or_annotation: "<cause/evidence/outcome>"
          replacement_shape: "<working replacement|none>"
          recipe_reference: "<recipe|none>"
          resource_reference: "<resource|none>"
          contract_conflict: "<yes|no|uncertain>"
          durable_gap_candidate: "<yes|no>"
      omitted_sensitive_values: "<yes|no>"
    COMMANDS_MATCH_HANDOFF: "<yes|no>"

Stop for Central adjudication. Include exact tested/final published SHA,
component outcome and archive attachment. No further implementation
slice or PR creation locally.

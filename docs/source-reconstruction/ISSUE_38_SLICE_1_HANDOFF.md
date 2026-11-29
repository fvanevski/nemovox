# Issue #38 Slice 1 — shared semantic adjudication and scoped evidence

## Authority and objective

Issue #38, parent #36; #37 is closed. The current deployed control is
7875a5f1bfa80d5587b05c2f772ecbea29963cd9, tree 6acb5b4a8c7a876f502a93745ef10d81c82d1aa5.
The issue body's original baseline predates #37; do not revert to it.
Candidate is issue/38 at the exact SHA/tree and handoff/driver blobs in
the kickoff. Central has already staged all substantive production code,
tests, documentation and evaluation tooling. This is one consolidated
candidate covering the shared proposal/refinement/comparator decision
contract, modality selection, and recording-scoped meaning-sensitive
terminology, not separate small experiments or a new correction stage.

LOCAL_AGENT_PRIMARY=build
LOCAL_HOST_VALIDATION=required
REPOSITORY_VERIFY_AUTHORITY=local-verify (confirm no equivalent trusted Actions)
SEMANTIC_REVIEW_AUTHORITY=central-owned
MECHANICAL_REMEDIATION=allowed
SEMANTIC_REMEDIATION=forbidden
REMOTE_UPDATE=bounded_mechanical_only
PR_CREATION=forbidden
MERGE=forbidden
DEPLOYMENT=forbidden
ISSUE_CLOSURE=forbidden

Read AGENTS.md and current resource/lifecycle docs. Governing objectives:
meaning-faithful natural English, preserve actual propositions and relations,
polarity, conditional scope, modality, participant roles, facts, names and
referents. Anonymous speaker is not grammatical subject/agent evidence.
Operator terminology remains authoritative within scope; advisory terms are
fallible, not global replacements. Literal captions and acoustics are
optional observations, not proof of speech/identity or source admission.
No extra whole-recording review, external MT, new models/dependencies,
caption requirement, persistent glossary, destination subtitle/reference,
episode-specific rules or #39 display work. Keep normal source recovery,
ASR, MT, native ledger, provider v5, renderer, CLI and Studio unchanged.

Central candidate: native prompt v16 -> mt_postedit_v17_proposition_evidence_scope.
Shared guidance replaces overlapping native semantic instructions, prioritizing
propositions rather than surface grammar and material distinctions in source
meaning. Caption routing prefers discriminating lexical evidence when
plausibly available, not a forced visual request. Comparative payload
distinguishes actual proposal citations from available associated alternatives
(including uncited literals within the same acquisition unit); existing
eligibility and conflict handling, not retroactive citations or source changes.
Relevant same-batch term hypotheses outside a keyed comparator decision subset
are retained as context_only, not verdict owners or accepted ledger entries.
Literal/citation relevance is not same-sense proof. No automatic term rewrites,
new accepted source correction or extra inference round. v3 review progress
schema unchanged; native policy signature invalidates old v16 progress.

A known design limitation: comparator only chooses between existing primary
and proposed English; it cannot invent a third translation. If proposal is
missing or both readings wrong, record that honestly. Prompt guidance is an
empirical hypothesis, not a deterministic guarantee of semantic correctness.
The additional regression tests certify contracts/transport, not model quality.

## 1. Materialize and authenticate exact worktrees

Use native Git and actual installed harness controls. Serena for targeted
semantic navigation/diagnostics, Probe supplemental, RTK for routine output
where filtering preserves evidence. Prior live hook rejected unprefixed
commands; use rtk proxy for exact refs, checksums, native exits, diffs and
failures as needed. OpenViking only bounded durable context, never authority
for mutable code, GitHub, CI, runtime or private raw evidence. Do not assume
historical V1 guard/lease interfaces or bypass a live denial.

Owner /workspace/nvidia-transcribe remains deployed at main. Verify actual
remote, clean tracked state, baseline and candidate refs; fetch exact objects
before reading candidate docs or imports. Match kickoff and record actual tree,
parent/ancestry, handoff blob and driver blob. If remote differs, return STALE.

    rtk proxy git remote get-url origin
    rtk proxy git ls-remote origin refs/heads/main refs/heads/issue/38
    rtk proxy git fetch --no-tags --refmap= origin refs/heads/issue/38
    rtk proxy git rev-parse FETCH_HEAD
    rtk proxy git cat-file -t <CANDIDATE_SHA>
    rtk proxy git rev-parse <CANDIDATE_SHA>^{tree}
    rtk proxy git rev-parse <CANDIDATE_SHA>:docs/source-reconstruction/ISSUE_38_SLICE_1_HANDOFF.md
    rtk proxy git show <CANDIDATE_SHA>:docs/source-reconstruction/ISSUE_38_SLICE_1_HANDOFF.md
    rtk proxy git fetch --no-tags --refmap= origin refs/heads/main
    rtk proxy git rev-parse FETCH_HEAD

From owner workspace create unique private ignored scratch with mktemp
(prefix outputs/issue38-slice1.XXXXXXXX). Use actual shell variables or
literal resolved paths; record them. Set OWNER, ROOT, BASE=ROOT/base,
CAND=ROOT/candidate; use actual owner .venv/bin/python and
.venv-studio/bin/python (PY and STUDIO_PY).
Use git worktree add --detach "$BASE" 7875a5f1bfa80d5587b05c2f772ecbea29963cd9
and git worktree add --detach "$CAND" <CANDIDATE_SHA>.
No owner checkout switch/reset/clean/stash, no deployment or unrelated service
restart. Record clean exact HEAD, actual complete net diff and imports in both
arms. Production delta only translation_review.py, recording_context.py,
review_execution.py. Confirm review_evidence.py blob
08c3879036c6c75be518eef66de55349264d702b in both, and exact unchanged source
recovery, translation, CLI/Studio, connected_units and renderer blobs.
Expected final net changed files: those three source modules,
tests/test_recording_review.py, tests/test_semantic_evaluation.py,
scripts/evaluate_semantic_review.py,
docs/source-reconstruction/SOURCE_RECOVERY.md and this handoff.
The previous #37 artifacts and deploy evidence are not mutable inputs.

## 2. Deterministic Verify

Confirm no equivalent current trusted Actions receipt; prior main had no
active workflows. Use actual candidate root and imports (PYTHONPATH=src:.).
Do not install dependencies or weaken checks. Run:

    rtk proxy env PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" tests/test_recording_review.py tests/test_semantic_evaluation.py tests/test_translation_review.py tests/test_deferred_review.py tests/test_connected_units.py tests/test_issue14_speaker_review_guards.py tests/test_offline_rerender.py
    rtk proxy env PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" --ignore=tests/test_studio_api.py --ignore=tests/test_studio_export_api.py
    rtk proxy env PYTHONPATH=src:. "$STUDIO_PY" -m pytest -m "not gpu" tests/test_studio_api.py tests/test_studio_export_api.py
    rtk proxy env PYTHONPATH=src:. "$PY" -m py_compile src/nvidia_transcribe/translation_review.py src/nvidia_transcribe/recording_context.py src/nvidia_transcribe/review_execution.py scripts/evaluate_semantic_review.py tests/test_recording_review.py tests/test_semantic_evaluation.py
    rtk proxy git diff --check 7875a5f1bfa80d5587b05c2f772ecbea29963cd9 HEAD

No artificial test-count target; focused overlaps broad. New coverage:
uncited admissible evidence through actual comparator and no invented
citation; complete acquisition-unit ownership and contradiction/negative
filter; relevant context-only same-batch terms survive subset recovery
without extending verdict ownership; v16->v17 key invalidation and current
resume; evaluation request digest and omitted-dialogue projection.
Existing source/MT, polarity/uncertainty veto, strict response/connected
allocation, valid term anchors, rejected-term isolation, malformed-response
recovery, transport, rendering and Studio tests remain valid requirements.

Local may correct routine command/interface/path/configuration friction,
isolated package metadata discoverability and genuine transient failures.
Mechanical-remediation lane only for proven semantics-preserving static
format/import order/whitespace corrections; inspect complete diff, rerun
invalidated gates and if necessary publish at most one ordinary non-force
commit to existing issue/38 after exact remote main/candidate precheck and
applicable current Build/Verify/Fresh-review guard. Read back final exact
SHA/tree, no force or blind retry. Do not edit prompts, semantic tests,
assertions, policies, resource checks or substantive logic. If a substantive
failure appears return actual minimal reproducer and exact failure; continue
unaffected safe gates. No need for intermediate approval for host tasks.

## 3. Authenticate resources and freeze compact comparison

Use actual deployed role registry, same resources/settings for both arms,
separate scratch outputs and managed model lifecycle. Record NInfer binary
SHA/build, actual invocation/model identity, configured worker identities,
GPU/service and lock before/after. Last qualified NInfer executable
3ab032ff5881091634f234f2400ed95708410d06484ebf67984693f63ad2b4ce.
Do not restore a historical executable; if changed run both arms on same
current runtime and record difference. No service/weight changes or downloads.
If isolated source imports affect worker package metadata inventory (prior
issue #37), append a metadata-only directory containing actual authenticated
owner distribution metadata to PYTHONPATH=src:.; no .py/.pth, no owner source
shadowing or fake metadata. Verify both arm imports and full resource
identity before receipt reuse. Otherwise use fresh bounded compatible work.

Authenticate retained #36 diagnostic archive
29190776f0ab63fc03f6fe8b88a4f5c55e809d520dd2cbbcb2798557c5a56a31
(previously located/authenticated in #37 Slice 3), #37 Slice 4
dd0655831b8273a39f100e3d7717350560a63534f584995cc385c1f88d548c6c,
and deployment archive
3cca40f959f5a058676bf7e41d70fc68780853bcb1f637c20803d02437a8bf47.
Use actual #36 projected decision records to locate exact collective-punishment
conditional, lexical override, actor/speaker and terminology cases; do not
invent IDs or assume source truth from reviewer reasons. If original archive
not found, bounded prior paths/receipts and known below cases; document any
missing failure reproduction. No historical full inference campaign.

Recommended authenticated AWE inputs (from #37 Slice 4):
native 4910b0cc3d0f77b21980ba55e352baf7b4b178cf284c04f8ac9845130f870629,
media 5a21d721d43401355c824ae3aff2d0ff681d7586589218ca4bcc76d18dfcff7a,
translated d8ce3ffef51c604a084482aaece8c3402c3ac1e9d32602e2ca19c48f4601c595,
presentation a7251ea1ed91c7b4afe92acd479e773c1e4a94e28d00aeaa76eaa72c96bd6c00.
223 native/selected events. HOB:
native f8c463ea427a12b4965e2fffc2d81f4f59b4dabb258a6cd44f8d8935473076d6,
media cf7fa8f758ab6e75ca8249bcd672826ea8fc359c5db0988e9d28e0c486ee02a0,
translated b67411c5fbedb40b69c2b60e81373ca6d0b1fdafee768ba50d78ef41bd660db8,
presentation f7fdfb595c80d137a9e04a110991f93ad3d8eade2ec5d1b76dbe1767ebab51f0.
422 native, 425 selected with authenticated existing interpretation.
These are retained input identities, not current output claims.
Use identical admitted native/selected/primary MT/presentation in both
arms; if retained compatible translated contract not available, regenerate
ordinary baseline from matching retained native and compatible source/MT
receipts once only if bounded and necessary; no complete AWE/HOB inference.
Do not alter old source selection or run fresh recovery on these episodes.

Freeze about 12-16 complete connected groups across AWE and HOB BEFORE
new inference, with a separate independent short control (section 5).
Expand complete allocations; number is a planning range not rigid cap.
Choose cases by actual failure/coverage, not cherry-picked outcomes.
Prioritize:
- actual #36 collective-punishment conditional rejection (exact group from
  diagnostic receipt), meaning-equivalent reformulation vs real conditional
  scope loss; actual #36 idiom/modifier-attachment case(s) if supported.
- HOB event-00389 (connected 388/389/390 in earlier native allocation):
  ambiguous subject/agency, voice label does not establish first person;
  preserve uncertainty, do not demand particular actor.
- AWE event-00199 faction/declaration (repeated modality regression in #37);
  event-00058 directive preservation and literal evidence, event-00062 or
  00167 adjacent/misattribution control.
- HOB event-00131 and relevant recurring title/name occurrences chosen
  from actual #36/source ledger. Include same-sense recurring concept with
  different English, competing different senses or distinct people with
  same title, and an incorrect/tentative earlier term if actual receipt
  supports it. Select enough repeated occurrences in a recording to
  expose real same-batch and prior-batch context; record actual batch
  geometry, not assume co-selection guarantees same batch.
- Correct primary and equivalent idiomatic/negative/conditional controls
  (HOB 00150/00151 only if actual complete clauses are meaningful controls;
  AWE 00033 or 00206; #36 controls). HOB caption-unavailable cases, ambiguous
  roles and at least one reserved within exposed recordings.
- No destination subtitles or oracle input. Include exact occurrence IDs
  and case rationale, existing source/primary/receipt hashes and source
  propositions, what is independently visible or otherwise established,
  uncertainty and exposure status. Reserve controls before either arm.
  Expected interpretations live ONLY in private evaluation inventory,
  never in inference prompts or production rules. Source text/frames are
  evidence, actual spoken truth may remain uncertain; model-only
  interpretation is not human ground truth.

## 4. One fresh matched selective evaluation

Same candidate driver path used in both detached roots (actual arm imports
from PYTHONPATH=src:.); driver blob and starting/final SHA in kickoff.
Read its actual flags. Freeze a plan once per recording using the admitted
completed retained contract, correct presentation and media SHA. Select
explicit IDs/optional reserved windows with complete connected expansion:

    rtk proxy env PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_semantic_review.py" freeze --baseline "$TRANSLATED" --baseline-sha256 "$TRANSLATED_SHA" --media-sha256 "$MEDIA_SHA" --presentation "$PRESENTATION" --plan "$PLAN" --context-max-bytes 160000 --evidence-budget 3 --visual-max-frames 6 --visual-thinking-budget 1024 --explicit-only --include "$ID1" --include "$ID2"

Use all frozen include/reserved arguments; actual retained glossary/resources
and same control settings. Use fresh isolated output roots, no old v16/v17
review receipts carried across arms. Authenticate plan hash after freeze.

    rtk proxy env PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_semantic_review.py" run --baseline "$TRANSLATED" --presentation "$PRESENTATION" --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --media "$MEDIA" --source-root "$ARM_ROOT" --expected-commit "$ARM_SHA" --model-resources "$RES" --output-dir "$ARM_OUT" --policy "$ARM_POLICY" --expected-native-prompt-version "$PROMPT_VERSION" --request-audit

Base ARM_POLICY=matched-baseline,
PROMPT_VERSION=mt_postedit_v16_structured_discourse_caption_contrast.
Candidate ARM_POLICY=candidate,
PROMPT_VERSION=mt_postedit_v17_proposition_evidence_scope.
Same review schema v3, provider v5, actual matched native source and
primary MT, resource/configuration/context/budget, no override of output
semantics. Include --glossary and actual role overrides only if needed to
match admitted settings. No #37 caption geometry rerun, no forced acquisition,
no prompt injection or hand-crafted expected output. Capture actual
evaluation-inputs.json, selected-results.json, review-summary.json,
request-audit.json. The new audit verifies original request and progress
digests, retains actual system/response/decision projections and selected
entries; original full private checkpoint retained host-side with digest.
Projection omits complete recording dialogue; never claim projection is
full prompt. Responses over size bound omitted with hash; retain relevant
bounded decisive excerpt from authenticated original if needed. If the
driver fails before audit generation, preserve actual progress and error.
Do not fabricate missing records or repair production behavior locally.
A deferred status is not a completed review. Compatible resume can finish
genuinely retryable/deferred bounded work (record actual requests and
terminal statuses, do not restart completed groups or inflate budgets).
One comparable rerun of a genuinely ambiguous/failed decisive pair allowed
if needed, retain all outcomes and reason; no best-of-N cherry-picking.
If obvious structural blocker or clearly harmful candidate, complete
unaffected controls and return negative/partial, do not spend on a broad
new experiment.

Prepare paired case table with actual source and timing, surrounding
material clauses, primary, initial proposal, evidence request and reason,
supplemented proposal, actual literal/acoustic/scene receipts and
association, comparison choice/reason, selected English, accepted term
records with reference IDs, comparison request SHA and audit pointers.
Include complete connected members, not a single fragment score. Grade
propositions: condition/consequence/scope, polarity, agency/patient/
addressee, referent/title/name, modality/quantity, chronology, idiom,
modifier attachment, naturalness. Distinguish improved/equivalent/worse/
unresolved; quantify correct-primary preservation, false acceptance,
false rejection of a genuinely better proposal, inadequate proposal
(no better choice), acquisition insufficiency, unsupported identity,
term conflicts and erroneous propagation. Record when exact comparison
inputs differ between arms. A changed proposal/comparator together is
an integrated candidate, NOT an isolated causal comparator experiment.
If better proposal is present and rejected, show exact two strings,
actual reason and source relation; otherwise do not claim that comparator
rejected an alternative it never received. If term variants reflect
different senses or normal grammar, do not count them as inconsistency.
Examine actual historical #36 records and current comparisons; no claims
of universal improvement or correctness based on self-reported model
reason. Central adjudicates source-grounded outcome; local supplies
evidence and provisional recommendations. No LLM-as-judge campaign.
Record actual stage counts, acquisition modalities, token/provider
timing, wall and GPU/resource use, deferred/retries. Check no more
mandatory stages or enlarged configured budgets.

## 5. Independent control and bounded public workflow

Use a separate short native recording to check changed semantic behavior
outside AWE/HOB. Prefer an available authentic current native-contract
non-Mandarin audio/video with condition/negation/role or ordinary correct
dialogue, ideally captionless. Existing legacy pre-MOSS French contracts
are not admitted; if suitable non-Mandarin media exists, one bounded
fresh native ASR of roughly 20-60 seconds is authorized to create an
authentic common input for both arms. No downloads, new corpus search
campaign or whole-episode work. Otherwise use authenticated independent
24s audio-only control:
media 211ad8bbb9ffbe0cd7d2adf4641595f0c1d5e9b35961f01925707194a764446e,
native 4b8ae6c285095428dc9c7bbbaca257a06421544a0d8af480a2d4d7a5f6ed46cf
(10 native events, independent recording previously used; NOT globally
unexposed). If both are conveniently available, choose one varied-language
and one audio-only only where incremental work is small; no need for
another model campaign. Freeze inventory before candidate output, report
exposure and actual source evidence. Use normal paired review-enabled
public CLI from SAME native contract, actual language/stream/resources,
fresh distinct output roots and matching source/MT receipts if admitted.
Do not require exact English across stochastic arms. Require unchanged
native and primary MT under equivalent inputs, no forced visual evidence,
no unsupported semantic role or materially worse already-correct result.

If matched result promising, qualify one candidate ordinary video CLI
with native 81.9-second fixture from #37:
media da83ca52041f4a31dc6fba5047d19152aae8eb5bfcfadde0f4a8e1e83f8a1edf,
native 985c9e217fa426bd08760bb68869f07d9330b9e23f842855694186ce59398b6a,
or a comparable admitted bounded fixture. Reuse matching actual prior
native/recovery/Riva input/receipt bindings, not old selected-review
progress. No need to re-ASR video or repeat #37 geometry experiments.
Same public command from each arm as applicable:

    rtk proxy env PYTHONPATH=src:. "$PY" -m nvidia_transcribe.cli generate-subtitles "$MEDIA" --recording-contract "$REC" --output-dir "$PUBLIC_OUT" --model-resources "$RES" --source-quality auto --source-language "$LANG" --target-language en --translator riva --translation-review balanced --review-evidence auto --formats srt,ass --audio-stream "$STREAM"

Actual matching flags/stem/glossary/render config. Use owner metadata-only
path only when authenticated. Exercise one bounded candidate primary-only
review off/evidence off, reuse matching receipts (no new review inference).
If candidate clearly not promising skip redundant expensive video workflow,
document condition; still exercise independent matched control and
deterministic checks where safe. If promising but one needed live public
fixture unavailable, select equivalent bounded fixture autonomously.
No PR or owner Studio deployment; Studio CPU mandatory, isolated live
Studio smoke optional only if private roots/port and no live alteration.

Repeat compatible completed candidate public invocation once. Report actual
MT/review hits and no new inference for completed compatible work, actual
provider calls and any deferred legit resume; one stable replay if initial
presentation binding legitimately changes. Preserve exact artifacts.
Offline rerender of complete admitted translated.contract.json AND
presentation.observations.json from one completed candidate job, same stem,
layout/settings and formats. Use public --re-render without media and
trace actual execve,connect if strace installed. Permit legitimate local
ldconfig library discovery; do NOT use old blanket subprocess audit hook.
Require no model/media subprocess or observed network connect and
byte-identical SRT/ASS for fixed admitted artifacts. No exact-output
identity across unrelated stochastic fresh arms. Preserve source/MT/
ownership, valid nonempty exports. Record actual counts from utterances/
native_dialogue/recovery ledger, not unreliable projection fields.
Include bounded actual source/native/selected projections and hashes;
count mismatch must be reported, not silently interpreted as zero.

## 6. Completion and evidence

Central owns promotion decision. PASS_FOR_CENTRAL_REVIEW requires meaningful
source-grounded net semantic improvement on the assessed representative
cases and independent control, no material new unsupported role/fact or
regression on correct controls, valid source/primary/connected authority,
actual evidence of better decisions not merely more changes/term mentions,
proportionate cost, completed deterministic/public/continuation/offline
gates and cleanup. It does not require every known ambiguous case solved.
Mixed results: report exact gains/regressions, classify by component and
recommend retain/reject/inconclusive, not automatic PASS. If one policy
element fails, no local semantic repair or new campaign; Central decides
whether to simplify, reject or consolidate. Do not force a positive
outcome. One consolidated handback; no further PR, merge/deploy/closure.

Verify owner checkout, configuration, original Studio invocation/health,
existing job receipt identities/states, owned service inactive, cooperative
lock acquirable, GPU allocation/unrelated workloads, models unchanged,
and no changes to /workspace/pyannote. Release only owned resources;
remove only campaign-created disposable worktrees/scratch after archiving
and verifying private evidence. Keep original retained input artifacts,
full selective checkpoints as private host receipts, and necessary bounded
job outputs. Record actual cleanup, not stronger claims than observed.

RESULT=PASS_FOR_CENTRAL_REVIEW | CANDIDATE_NOT_PROMISING |
PARTIAL_QUALIFICATION | BLOCKED | STALE

Private archive:
$OWNER/outputs/handbacks/issue38-slice1-<UTC-run-id>.tar.gz
Safe regular relative files, manifest and SHA256SUMS exact membership,
sizes/digests, archive byte count/member count/SHA256. Actual operator
attachment, not public repo. Exclude credentials/full private configs,
full original media/PCM, model weights, unrelated jobs, enormous caches
and full recording dialogue when compact projection suffices. Preserve
original checkpoint hashes and host paths for bounded reinspection.
Archive:
- identity.json, delta.txt, unchanged-inputs.json: exact refs/trees,
  imported code, prompt/provider/worker/runtime identities, any
  mechanical edits and exact push/readback, unchanged source/MT proof.
- verify.json, test-logs/: actual commands/exit status and source bindings.
- inventory.json, plans/, prior-evidence.json: prefreeze rationale,
  source/media/primary MT and presentation hashes, #36 failure mechanism
  evidence and prior #37 equivalence; control exposure.
- paired-cases.json, metrics.json, term-consistency.json, receipts/:
  per-arm evaluation-inputs, selected-results, review-summary and
  request-audit projections, actual decisive source-only frames where
  relevant, source/primary and connected ownership checks; complete
  outcome counts, actual roles/conditional/idiom/terms/routing differences,
  comparator failure classes, source-grounded vs model-only distinctions,
  token/time/calls/deferred/failures.
- smoke.json, controls.json, downstream/: bounded public workflows,
  admitted native/selected/source/primary bindings, artifacts and hashes,
  resume and offline trace, independent and correct-control verdicts;
  actual omitted gates/reasons.
- cleanup.json, report.md, friction.yaml, manifest.json, SHA256SUMS:
  terminal disposition, limitations, cleanup and private archive receipt.

Canonical friction no-events:
    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"

For material events use:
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

Return exact tested/final remote identity, component recommendations,
actual terminal evidence archive, and whether no further campaign is
needed. Stop for Central independent adjudication, no PR creation.

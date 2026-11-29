# Issue #38 Slice 3 — bounded supplementary recovery and final qualification

## Authority and objective

Deployed control main 7875a5f1bfa80d5587b05c2f772ecbea29963cd9, tree 6acb5b4a8c7a876f502a93745ef10d81c82d1aa5.
Prior Slice 2 candidate (v18) 40e151c0e17855ac5431133f738146be9bedb043,
tree bfa40be2aebee315dbbdff0ab6efcd4d9251e6d2. Its authenticated private
archive issue38-slice2-20261129T215340Z.tar.gz SHA256
54e4755ea6435ac0ffdcad00c086fdcb18749b05894c9c336d217f8a9dd595c7.
Central accepted deterministic execution and substantive v18 semantic
gains; withheld promotion only pending bounded correction of the public
supplementary completion failure. Other residuals remain documented:
AWE 00155 lexical evidence weighting, HOB recurring romanization,
ambiguous HOB agency, Japanese interlocutor-role comparator failure.
Do not redesign prompts to chase them or claim they are resolved.
No PR exists; issue #38 and parent #36 open, predecessor #37 closed.
This handoff supersedes Slice 1/2 execution, not their actual evidence.
Exact staged head/tree/handoff/driver blob are in kickoff.

LOCAL_AGENT_PRIMARY=build
REPOSITORY_VERIFY_AUTHORITY=local-verify
SEMANTIC_REVIEW_AUTHORITY=central-owned
LOCAL_HOST_VALIDATION=required
MECHANICAL_REMEDIATION=allowed
SEMANTIC_REMEDIATION=forbidden
REMOTE_UPDATE=allowed
SOURCE_REMOTE_UPDATE=allowed (exact predetermined documentation removal and bounded mechanical lane only)
EVIDENCE_REMOTE_UPDATE=forbidden
EVIDENCE_ROOT=none
EVIDENCE_PACKET_REQUIRED=yes
PR_CREATION=forbidden
MERGE=forbidden
DEPLOYMENT=forbidden
ISSUE_CLOSURE=forbidden

Central staged all substantive production code, tests, diagnostic and docs.
Only production difference since v18 is translation_review.py:
- policy identity mt_postedit_v19_supplement_recovery invalidates old
  v16/v17/v18 progress; v3 schema, v5 provider and ALL ordinary v18 semantic
  prompts, selection rules, terminology/evidence authority unchanged.
- genuine native output exhaustion = finish_reason length AND native
  stop reason max_tokens. Permit the already-existing keyed supplementary
  recovery once after this failure, with actual reason-specific instruction.
  Existing citation/discourse recovery unchanged.
- same complete connected allocation, exact per-target caption choices,
  same evidence, strict parser, same comparative selection and fallback.
  No partial JSON salvage, no invented citations, no extra acquisition,
  no extra mandatory stage, no larger token ceiling. Failed recovery
  remains deferred preserving primary MT. Actual failed attempts retained;
  compatible v19 resume must retry incomplete only.
- private driver replay-supplement builds alternate geometry from an exact
  hashed historical request/checkpoint and contract; one managed client
  request under original controls and admitted resource, validate with
  actual parser and caption validator. Diagnostic only: cannot change
  production progress or establish comparative selection.

The v18 public failure was a repeated identical incomplete response:
42,930 characters, 1,294 after trailing whitespace strip; generated the
supported English but ended inside discourse_terms, without completing
required JSON/citations. Original and repeated response choices digest
9e9877b62e50c6c1fc8760fffb11cfdd716b1722ef55fcefb22cef486f4b9839.
Actual archived original/replay request schemas and payloads matched.
This establishes application recovery gap, NOT proven decoder root cause.
No NInfer source/build/service/model/config change or token budget increase.

## 1. Exact materialization and prescribed consolidation

Read candidate AGENTS.md and applicable resource/lifecycle docs. Use actual
installed role/guard contract; no evasion. Serena for scoped inspection
and diagnostics; Probe supplemental; RTK routine output, rtk proxy for
authoritative refs/hashes/diffs/exits and when live hook requires it.
OpenViking for bounded durable context only, never mutable authority.
Actual native git/systemd/GPU/interpreters for host facts.

From OWNER=/workspace/nvidia-transcribe:
    rtk proxy git remote get-url origin
    rtk proxy git ls-remote origin refs/heads/main refs/heads/issue/38
    rtk proxy git fetch --no-tags --refmap= origin refs/heads/issue/38
    rtk proxy git rev-parse FETCH_HEAD
    rtk proxy git rev-parse <STAGED_SHA>^{tree}
    rtk proxy git rev-parse <STAGED_SHA>:docs/source-reconstruction/ISSUE_38_SLICE_3_HANDOFF.md
    rtk proxy git show <STAGED_SHA>:docs/source-reconstruction/ISSUE_38_SLICE_3_HANDOFF.md
    rtk proxy git fetch --no-tags --refmap= origin refs/heads/main
    rtk proxy git rev-parse FETCH_HEAD
Use actual exact staged SHA from kickoff. Stop STALE for unexpected ref
movement. Verify owner at deployed exact main, clean tracked, preserve
untracked/ignored files, live Studio, existing jobs/configuration.
Create unique ignored scratch:
    ROOT=$(mktemp -d "$OWNER/outputs/issue38-slice3.XXXXXXXX")
    CAND="$ROOT/candidate"
    PY="$OWNER/.venv/bin/python"
    STUDIO_PY="$OWNER/.venv-studio/bin/python"
    rtk proxy git worktree add --detach "$CAND" <STAGED_SHA>
No baseline worktree needed unless necessary for a specific static
comparison; native git show/diff exact object sufficient. No owner
switch/reset/clean/stash or deploy. Record actual working dirs.

Central-prescribed deletion (implementation integration, NOT mechanical
remediation, no local selection/design): remove exactly two superseded
development-only handoffs, both mode 100644:
    docs/source-reconstruction/ISSUE_38_SLICE_1_HANDOFF.md e437941a15db15e66224d7a266c07f6de3f61705
    docs/source-reconstruction/ISSUE_38_SLICE_2_HANDOFF.md ece7549cf7f5f2701231a3996a4007a5b4fc4add
They are added only on issue/38, superseded by this handoff, not production
or test inputs. Preserve immutable historical commits/archives. Verify
actual git ls-tree mode/blob and complete tracked reference search before
deletion; historical text mentions are not live consumers; stop for
unexpected active consumer. Central content CAS cannot delete files,
so local exact git rm is the transport. In CAND:
    rtk proxy git rm -- docs/source-reconstruction/ISSUE_38_SLICE_1_HANDOFF.md docs/source-reconstruction/ISSUE_38_SLICE_2_HANDOFF.md
    rtk proxy git diff --cached --name-status
    rtk proxy git diff --cached --check
    rtk proxy git write-tree
Require only these two deletions, compare predicted tree to resulting tree.
Create one native commit (no push yet), e.g.
    rtk proxy git commit -m "Issue #38: remove superseded qualification handoffs"
Record exact parent, commit and tree; verify complete net diff against main
and prior Slice 2, actual imports and tracked clean. Final net paths exactly
10 absent any separately approved mechanical change:
    docs/source-reconstruction/ISSUE_38_SLICE_3_HANDOFF.md
    docs/source-reconstruction/SOURCE_RECOVERY.md
    scripts/evaluate_semantic_review.py
    src/nvidia_transcribe/caption_context.py
    src/nvidia_transcribe/recording_context.py
    src/nvidia_transcribe/review_evidence.py
    src/nvidia_transcribe/review_execution.py
    src/nvidia_transcribe/translation_review.py
    tests/test_recording_review.py
    tests/test_semantic_evaluation.py
Nine retained existing net paths plus current handoff. Only production
delta vs Slice 2 translation_review.py; verify exact unchanged shared
semantic policy, ordinary proposal/supplement/comparator prompts and
all other source blobs. In particular v5 provider blob
0a9012621ac4940801acedebc6d06e9b9f79474f, caption_context.py
a32cf8c2379243e92d6b3d4919c4e2ef393f8617, recording_context.py
e5cd6c868f13f626bd0d067ef47ede7bdf33622f, review_execution.py
dd5c56ba4593ed06ca65adcc431ff4336f7ba1c6 are identical to Slice 2.
No further deletion. The 10-path net inventory includes modifications
relative to deployed main, not 10 additional Slice 3 modifications.

## 2. Deterministic verification

Confirm no equivalent trusted exact-head Actions receipt; if absent use
local-verify as previously. From final CAND (actual isolated imports):
    rtk proxy env PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" tests/test_recording_review.py tests/test_semantic_evaluation.py tests/test_translation_review.py tests/test_deferred_review.py tests/test_connected_units.py tests/test_issue14_speaker_review_guards.py tests/test_offline_rerender.py
    rtk proxy env PYTHONPATH=src:. "$PY" -m pytest -m "not gpu" --ignore=tests/test_studio_api.py --ignore=tests/test_studio_export_api.py
    rtk proxy env PYTHONPATH=src:. "$STUDIO_PY" -m pytest -m "not gpu" tests/test_studio_api.py tests/test_studio_export_api.py
    rtk proxy env PYTHONPATH=src:. "$PY" -m py_compile src/nvidia_transcribe/translation_review.py scripts/evaluate_semantic_review.py tests/test_recording_review.py tests/test_semantic_evaluation.py
    rtk proxy git diff --check 7875a5f1bfa80d5587b05c2f772ecbea29963cd9 HEAD
No test-count target. Existing connected citation tests now also cover
genuine length/max_tokens with incomplete JSON, bounded keyed recovery,
exact per-row caption constraints, contradictory frame exclusion, complete
atomic ownership, failed recovery preserving primary, retry reusing
observations and completed neighbor, completed replay no inference.
Validate v16/v17/v18 -> v19 invalidation and current v19 reuse. Diagnostic
helper rejects non-native length, authenticates exact record/request and
does not mutate input. Preserve actual existing validation gates.

Routine host path, import, metadata-only directory reconciliation, safe
transient service recovery, command and resource discovery are authorized.
Optional mechanical lane ONLY proven semantics-preserving static fixes.
Do not change policy/prompt/logic/schema/test expectations to make pass.
If needed consolidate separate bounded mechanical commit, inspect complete
diff, rerun invalidated gates, bind evidence to final SHA. Required live
Verify/Fresh-review publication checks as applicable; no duplicate Central
semantic review. If substantive failure, return exact reproduction and
actual logs, complete unaffected safe work. No redesign locally.

## 3. Authenticate prior evidence and exact failed request

Authenticate prior Slice 2 archive and original retained host checkpoint/
contract and input identities. Source root retained:
$OWNER/outputs/issue38-slice2.aSelmnWl (actual paths resolve from host
receipts; do not guess filenames). Use replay1 checkpoint SHA256
24b81b051666abda8c92ba56d3019d014e21dcea2962bc930f4add939737e3ab
and its matching translated contract SHA256
bbd0b0f57c7f007ba476a5ca58d66fb2797d5d6ddd3603bc63f9095ff4a3da1a.
Exact second failed request key
c0a1a4369ea08ef260112ec4dff264b9e8d0ab775350ccb8f5d3c2223a69803b
in batch 45d86878a06c4e3dba4dd2d3ccaa679dc62c165be59abd3cd2e1a355282dce5c.
Original failed request e0a3b45aa0c0e0883df28394d126133d57120938b5417f977ca477c5d9c0d1b8.
Initial checkpoint SHA256
1796800b6135346894dcff2fdcb63b1936e4bb05d8dbaf42cb61970f49f2e48c,
initial translated contract e8253cafe03c90460864a8f2e2954b75dcd3cf58389c9cd3ee3992775de93678
only if authentic initial snapshot exists; prefer replay1 exact pair.
Both failures have exact response digest
9e9877b62e50c6c1fc8760fffb11cfdd716b1722ef55fcefb22cef486f4b9839,
schema digest 5f3628012e5557781017da024585eddf0b60881f223c94b79529473e5eb6b262.
Observed 8192 -> 16384 ceiling, thinking budget 2048, xhigh. Actual
settings and resource identity admitted from historical contract; no
forced lower/greater budget, new decoding knobs or model change.
Retain prior archive and full checkpoints read-only. If exact checkpoint
unavailable do not reconstruct omitted context from audit projection.
Record diagnostic limitation, continue ordinary workflow.

Capture owner service/lock/job/config/GPU before state. Authenticate
actual runtime and review resource fingerprint, NInfer binary SHA256
3ab032ff5881091634f234f2400ed95708410d06484ebf67984693f63ad2b4ce
and build/model/worker identities relative to prior. If changed use
current admitted state and note qualification equivalence limits. No
restore historical binary or implicit downloads. Prior full matched AWE/
HOB 22 completed occurrences, Japanese ordinary both arms, controls,
source/primary, cost and failure decisions are retained empirical
provenance for unchanged ordinary v18/v19 paths. Do not relabel as
fresh v19 model outcomes. No rerun of AWE/HOB/Japanese campaigns unless
specific new failure in unchanged mechanism requires bounded diagnosis;
no new corpus. Summarize residuals honestly, do not claim universal
semantic superiority or isolated contribution of context_only transport.
Actual source/MT, geometry, ownership invariants rechecked deterministically.

## 4. One historical alternate-geometry diagnostic

If exact historical full checkpoint/contract available, execute staged
private diagnostic from final CAND with actual import root. No inference
on the already twice-exhausted original geometry. No prompt editing.
Use fresh output file, exact final local HEAD and candidate driver:
    rtk proxy env PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_semantic_review.py" replay-supplement --checkpoint "$OLD_CP" --checkpoint-sha256 "$OLD_CP_SHA" --request-sha256 "$OLD_REQUEST_SHA" --contract "$OLD_TC" --contract-sha256 "$OLD_TC_SHA" --source-root "$CAND" --expected-commit "$FINAL_SHA" --model-resources "$RES" --output "$ROOT/supplement-replay.json"
Use --review-resource only if admitted original explicit role override.
Actual current configured lifecycle and existing identity validations.
Append authenticated metadata-only directory to PYTHONPATH if needed;
no .py/.pth or owner source shadowing. Verify actual imported code and
metadata/resource identities. Driver performs one alternate logical
request; transport retains existing bounded internal retry ceiling.
Exit 0 = complete parsed keyed proposal with admitted caption citations
checked (empty permitted); does NOT mean semantic or comparative
acceptance. Inspect actual corrected text, reason, citations and
response/schema/message digests. No production admission, no comparison,
no source/MT mutation. Exit 1 or error: retain actual response/diagnostics
where available, native failure, no repeated diagnostic to obtain a
favorable answer. Ordinary public qualification still meaningful and
authorized if safe. If driver preflight rejects missing/mismatched
inputs or source, do not bypass; report exact blocker and continue
ordinary workflow. If diagnostic genuinely unavailable, ordinary natural
recovery with actual receipts can satisfy live recovery evidence.
No other replay harness/decoder experiment.

## 5. One ordinary current public video qualification

Same authenticated 81.9s fixture as #37/#38:
media SHA256 da83ca52041f4a31dc6fba5047d19152aae8eb5bfcfadde0f4a8e1e83f8a1edf
native SHA256 985c9e217fa426bd08760bb68869f07d9330b9e23f842855694186ce59398b6a.
Use actual native input, language zh, audio stream and exact admitted
resource/glossary/settings. No fresh whole media ASR or forced caption
request. Fresh output root; reuse matching authenticated ordinary source/
MT receipts only through supported admission. Previous copied recovery
checkpoint failure is NOT permission to bypass validation; clean bounded
run if needed. No v18 review checkpoint reuse under v19, no diagnostic
response injection, no hand-edited source/English. From final candidate:
    rtk proxy env PYTHONPATH=src:. "$PY" -m nvidia_transcribe.cli generate-subtitles "$MEDIA" --recording-contract "$REC" --output-dir "$PUBLIC_OUT" --model-resources "$RES" --source-quality auto --source-language "$LANG" --target-language en --translator riva --translation-review balanced --review-evidence auto --formats srt,ass --audio-stream "$STREAM"
Use actual same output stem/layout and current settings; record commands.
Ordinary expected budget and resources. Inspect actual nomination,
observation association, proposal, any keyed recovery and comparative
choice, selected English, real native/selected/primary rows, output
hashes, calls/tokens/time/deferrals. Capture actual caption receipts
and request audit especially 00005 at 34.050–35.250s and adjacent
dialogue. Previously authenticated literal supports half-god meaning;
do not require exact wording, and do not override normal comparator.
Compare complete public output to accepted #37 and v18; no loss of
supported correct meaning, no new material regression, valid SRT/ASS.
If public completes directly without exhaustion that is valid; prove
historical alternate geometry through diagnostic and deterministic tests,
not claim natural recovery occurred. If public naturally exhausts,
verify single keyed recovery, actual response/citations and normal
comparator result. If incomplete, one ordinary compatible continuation
allowed only for legitimate incomplete work; retain first outcome,
actual different recovery geometry, all failures and costs. Do not
replay unchanged twice-failed logical requests indefinitely or best-of-N.
If both geometries fail reproducibly or correct evidence is rejected,
report PARTIAL/CANDIDATE_NOT_PROMISING with exact failure; do not
escalate into NInfer modernization. If public does not nominate
caption and loses supported meaning, report actual limitation, not
force acquisition or accept solely on diagnostic. No full episode work.

Public audit from same final CAND, hashed actual checkpoint and contract:
    rtk proxy env PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_semantic_review.py" audit --checkpoint "$CP" --checkpoint-sha256 "$CP_SHA" --contract "$TC" --contract-sha256 "$TC_SHA" --output "$AUDIT"
Retain actual request projection(s), digest full private original, failure
and completed decision receipts, associated caption/evidence frames,
source/MT/selected projection and artifact bytes. Actual counts from
utterances/native_dialogue/source_interpretation. Distinguish observed
response, admitted proposal and selected final interpretation. Record
initial/recovery request count; internal token retry separate. No
fabricated missing fields. If job blocked before contract available,
audit actual --include IDs from authenticated input where checkpoint
exists. Inspect actual output not solely summary success.

## 6. Compatible continuation and offline reproduction

When ordinary v19 public completes, rerun same invocation once, record
actual compatible MT/review/acquisition cache hits and zero new model
inference (trace execve/connect or actual service/worker receipts),
exact same admitted artifacts/exports. One stable replay if presentation
binding legitimately changes; incomplete/deferred retry is not completed
cache hit. If candidate remains incomplete, prior completed JA30 v18
resume and current deterministic v19 reuse tests retained with explicit
limitation; no new language campaign for ceremonial cache proof.

Offline rerender complete admitted translated.contract.json AND
presentation.observations.json, same stem/settings/layout/formats,
scratch output, no media:
    rtk proxy strace -f -e trace=execve,connect -o "$ROOT/rerender.strace" env PYTHONPATH=src:. "$PY" -m nvidia_transcribe.cli generate-subtitles --re-render --episode-stem "$STEM" --output-dir "$RERENDER_OUT" --formats srt,ass
Copy admitted artifacts into RERENDER_OUT with actual correct paths,
use exact actual flags from previously successful command. No invented
render-subtitles subcommand. Ordinary ldconfig permitted; no observed
network, model/media subprocesses, byte-identical SRT and ASS. No
blanket subprocess audit hook. Primary-only off and independent
captionless ordinary results from Slice 2 retained since unchanged
production path; deterministic off tests re-executed. Do not repeat
prior primary-only or Japanese/Mandarin control just for a new SHA.
Studio CPU required; no live owner restart or deployment.

## 7. Publication, preservation and terminal handback

Verify exact local final commit/tree and complete final diff, owner
unchanged, existing Studio invocation/health and actual prior job
receipt hash inventory preserved, private configuration hashes unchanged,
owned review service inactive/idle expected, cooperative lock
reacquisition/release through actual safe mechanism, unrelated GPU
workloads/models and /workspace/pyannote untouched. Capture before/after
actual nonsecret identities; no stop of unowned or connected service.
Only recover verified idle owned service according to current lifecycle
contract. Remove disposable worktree(s) after final publication and
evidence packaging; retain necessary private checkpoints/logs/input
provenance in ignored scratch and report retention honestly.

Publish consolidated deletion commit (and permitted mechanical commit if
needed) once on existing issue/38 only after deterministic qualification,
required current Build/Verify/Fresh-review publication authority and
exact remote preflight. No force, blind retry, branch deletion or main
mutation. Check remote main and issue/38 match kickoff, local final
ancestry fast-forward from exact staged head; push:
    rtk proxy git push origin HEAD:refs/heads/issue/38
    rtk proxy git ls-remote origin refs/heads/main refs/heads/issue/38
Require actual final exact remote readback; if conflict stop STALE.
If deterministic failure prevents publication, preserve local exact
candidate identity and return BLOCKED/partial as appropriate. Negative
semantic qualification can still be reported at deterministically
qualified consolidated exact head, not approval for promotion.
No PR creation or merge/deployment/closure.

RESULT=PASS_FOR_CENTRAL_REVIEW | PARTIAL_QUALIFICATION |
CANDIDATE_NOT_PROMISING | BLOCKED | STALE
PASS requires deterministic gates, exact complete final delta, actual
bounded recovery evidence (historical diagnostic or natural production
recovery), ordinary completed public v19 supported lexical meaning,
source/primary/ownership preservation, compatible completed replay,
offline bytes and cleanup. Actual diagnostic validated proposal alone
is not end-to-end qualification. Preserve accepted Slice 2 gains and
residuals as scoped prior evidence; no requirement to solve every
ambiguous case. If one diagnostic fails but ordinary live recovery
succeeds, report both and let Central adjudicate; do not conceal
historical failure or manufacture PASS. No further semantic campaign
authorized. Central alone decides final promotion and whether residual
decoder issue merits separate tracking.

Seal one private $OWNER/outputs/handbacks/issue38-slice3-<UTC>.tar.gz.
Exact regular safe relative members, manifest.json payload sizes/hashes,
SHA256SUMS includes manifest and all payloads (not itself), full archive
SHA256/size/member count. No credentials, full private configs, original
media/PCM, weights, unrelated jobs, full recording dialogue where bounded
projection sufficient. Full checkpoint and source evidence host-side.
Required:
- identity.json, delta.txt, deletion-inventory.json, unchanged-inputs.json:
  staged/final/base/prior refs/trees/blobs, exact import/runtime and policy,
  deletion preimages/predicted tree/commit, publish/readback, unchanged
  ordinary semantic policy and provider/source/MT.
- verify.json, test-logs/: actual commands, exits, native test results.
- prior-evidence.json: archive authenticity and per-gate equivalence,
  prior outcome limitations, exact failed checkpoint/request/schema/
  response digests, input paths private.
- recovery.json, receipts/: historical alternate request/response
  diagnostic, native attempt telemetry, parser/citation result, actual
  public audit and selected/source/MT/evidence projections, distinction
  between first failure, alternate, comparison and final selection,
  bounded source-only frames/receipts if necessary, costs and residuals.
- smoke.json, downstream/: actual public workflow/status, initial and
  replay artifacts, offline trace and byte hashes; actual omissions.
- cleanup.json, report.md, friction.yaml, manifest.json, SHA256SUMS:
  terminal status, actual preservation, cleanup and private archive.
Return actual archive to operator for attachment. Do not publish private
evidence to GitHub. Canonical friction:
    COMMAND_SHAPE_FRICTION:
      encountered: "no"
      events: []
      omitted_sensitive_values: "no"
    COMMANDS_MATCH_HANDOFF: "yes"
For actual material events:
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
Return exact tested and published head/tree and one terminal handback.
Stop for Central independent adjudication, no further local campaign.

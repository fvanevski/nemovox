# Issue #36 — bounded semantic arbitration qualification

Central owns v23 implementation. This is one final focused experiment after
integrated gate failure (issue comment 7289581558), not a new roadmap.
Current deployed base d57c78c2e013e1cd8367e1b3672f34068698ca24,
tree 5fd1af473ed7748b32e1b5bd33f0d386ac5d2d63. Candidate on issue/36
per kickoff. #37/#38/#39/#41 remain closed. No PR until Central adjudication.
The integrated archive SHA256 a7e45f5db97c97043508684e1eba1a17441b00a064934dc4248da78af12e1b6c
binds the ordinary comparison; current scratch issue36-final.3TPCoLSI.
The Japanese independent control has become development-exposed.

## Mechanism and limits

v23 changes only native comparison response/selection and existing
supplementary reconsideration guidance. Each candidate assessed independently:
preserved, material_defect, uncertain; exact owned source/caption anchor
required for a decisive preserved/material_defect contrast. That contrast
determines choice even if model preference differs. Other contrasts use
the explicit model preference and existing guards. Invalid outputs use
existing bounded keyed recovery; no new inference stage, model, budget,
source/MT changes or renderer change. The anchor validates literal
grounding, not semantic truth; assessments remain fallible. Supplement
reconstructs source relations instead of blindly substituting a new
lexical reading. No new acquisition or desired-output injection.
Do not alter prompts or tune locally. Original polarity/uncertainty,
atomic allocation, provenance and no-video guards still govern.

## 1. Bootstrap / deterministic verification

Authenticate origin, actual remote main/issue/36, exact base/candidate
commit/tree/blobs, clean owner, live Studio and runtime/resource identities.
Use private ignored mktemp -d scratch under owner outputs, umask 077.
Detached BASE and CAND worktrees with owner .venv/bin/python and
.venv-studio/bin/python; cwd per arm and PYTHONPATH=src:. Verify actual
package/script imports and installed distribution provenance. Read AGENTS.md.
Use rtk proxy when live hook requires raw native commands.
From CAND:
    env PYTHONPATH=src:. "$PY" -m pytest -q -m "not gpu" tests/test_recording_review.py tests/test_connected_units.py tests/test_comparison_arbitration.py tests/test_semantic_evaluation.py tests/test_translation_review.py tests/test_deferred_review.py tests/test_issue14_speaker_review_guards.py tests/test_offline_rerender.py
    env PYTHONPATH=src:. "$PY" -m pytest -q -m "not gpu"
    env PYTHONPATH=src:. "$STUDIO_PY" -m pytest -q -m "not gpu" tests/test_studio_api.py tests/test_studio_export_api.py tests/test_studio_exports.py
    env PYTHONPATH=src:. "$PY" -m compileall -q src scripts
    git diff --check BASE_SHA HEAD
No count target. Preserve raw errors. Confirm all native keyed response
test producers satisfy new schema, legacy non-native comparison unchanged,
asymmetric both directions, uncertain/equal choice, owned anchor rejection,
atomic allocation, compatible replay and incompatible v22 invalidation.
Central code/tests not yet run; substantive failure returns Central.
Routine host, path, import, scratch, resource admission, invocation and
evidence corrections autonomous. One bounded mechanical syntax/static
repair allowed only if demonstrably semantics-preserving; record raw
diff, exact local SHA/tree, reverify affected gates; no remote push.
Do not modify tests to conceal failure or author substantive implementation.
Continue independent safe work if one path is blocked.

## 2. Freeze exact comparator experiment before inference

Authenticate prior archive/checkpoints and original translated contracts
from actual final Studio jobs, with below SHA256:
JA90 job 14e05635d93541278b961438da362ed0
    checkpoint 21adcb971b2577ff126a7fa3e983ca7c6de61268ba1d2a5bd5ea067fb26e311d
    contract b2088585637a6667508f6fc84a516f8cd12c71ea276c043c7ea564fd68161301
AWE job 8abce27ffcf040878f7bc68774b7edd4
    checkpoint b296dc1b4c753f74129617eb89cdad4d0627f4d2ed4b4f815af3164d94dd5e77
    contract bbb0f1a6adc6111152d80324c165ac464c83791a3ba1b0c21df551ec8e0cb592
HOB job c1266e46d67f4f68ad3e53cd178aeb8d
    checkpoint 28df72051a6af7ab0bde0e09f104478de2ec03f74e7d7675ac49a04b3f9188d0
    contract 6c4e660a4dc148174cab0be70516115705e9455d8d52c2431e1728a06573bcee
Use full original checkpoints, not archive projections. All request
hashes below are actual archived complete comparison request IDs.
Frozen batch matrix (whole original request, all original keys):
JA90 cca54f57d81a60dbe716eb1ba298f43ae46c6705a246a404de5fdd83fe134328 (00011, 12 verdicts)
JA90 30b306b9667ceeba473b9312213f8ab529149d8dd68eafcff603501091c54a86 (00016, 7)
AWE d43d865bcd1028df3955715ab1bb4626799d7bd396087f278b1c679d9f73c5a2 (00060, 7)
AWE fd4966a2a628f9314a29a71861f2af49d2a3a65693fbc67566c59e37b8487da2 (00107, 6)
AWE 9f27fb5444c2da5697c762e81ff7a3fea8e832a483833bf83d5c816972d07bad (00155/157/164, 10)
AWE 4f40f6271e9730d0fda932fb9561020bbc789554a7a870f9ccf06f28b664119f (00206, 11)
HOB de2dc6528c7a6cee6b1348a700bb327a337409d327a2c21f3c9a28bdd26b2a3f (00150, 8)
HOB 6d137c5047dcbabe93d6b73a3c751c1a77b69a51604a51a6a257f690649e3df9 (00389, 6)
Eight matched pairs (67 verdicts each arm), plus one predeclared reversed
order repeat of decisive JA90 batch (12 verdicts). Fresh BASE v22 and
CAND v23, alternate order across batches; retain historical v22 outcomes
as third contextual arm, not substitute for fresh matched comparison.
All other actual keys are ordinary/connected controls; do not select
only favorable targets. Freeze actual full request/contract identities,
expected source-grounded distinctions, unresolved cases and exact arm
order before outputs. If missing historical input, use authenticated
alternative request from same cohort before inference, document why;
do not manufacture input or desired outcomes. If decisive JA90 full
receipt unavailable, report blocked for isolated comparator experiment,
continue safe independent verification. No additional broad corpus search.

## 3. Run exact frozen comparator pairs

Use Central-authored scripts/evaluate_comparison_arbitration.py from CAND,
cwd ARM_ROOT with explicit PYTHONPATH=src:. Actual full request data and
schema remain host-private; same payload and resources, only response
contract/system delta. Exact comparison settings 1024 thinking, xhigh,
temperature 0 and original max tokens. No new proposal or acquisition.
For each original request and arm:
    env PYTHONPATH=src:. "$PY" "$CAND/scripts/evaluate_comparison_arbitration.py" --source-root "$ARM_ROOT" --expected-commit "$ARM_SHA" --arm "$ARM" --checkpoint "$CP" --checkpoint-sha256 "$CP_SHA" --contract "$TC" --contract-sha256 "$TC_SHA" --request-sha256 "$REQ_SHA" --model-resources "$RES" --output "$ARM_RECEIPT"
ARM baseline or candidate. Actual review resource override if needed.
Use current authenticated managed lifecycle, identical actual runtime;
if resource fingerprint fails, do not bypass admission. Record drift
and exact cause. Driver validates original completed request, wrapper,
owned source/MT/proposal and original decisions, uses production schema/
parser on each arm. Diagnostic outputs are not production selections:
existing later polarity, uncertainty and allocation guards still apply.
No diagnostic recovery experiment; retain invalid/incomplete outcome.
Report actual logical/transport calls, tokens, elapsed and invalid
responses. Compare both assessments, anchor, model preference and
derived choice; inspect whether every claim is supported by source,
both exact strings and evidence. Literal anchor alone is not semantic
proof. Compare all 79 paired verdict evaluations including repeated 12,
not independent samples. Require meaningful recovery of explicit
prohibition, preservation of correct positives/ordinary controls, no
material new selection loss, no disproportionate completion failures.
Both candidates may be flawed; do not count choosing either as repair
unless it improves actual meaning. No claims that this isolated replay
is production acceptance. Do not inject desired label/source translation
or grading rubric containing expected answers into inference.

## 4. Matched ordinary selected review — supplement and integration

Use existing evaluate_semantic_review.py freeze/run from exact arms.
Freeze AWE 00155/157/164, 00060/107, plus 1–2 ordinary/role controls,
complete connected groups, against actual final AWE translated contract
and original presentation (no new answer leakage). Include exact JA90
00011 and a few ordinary surrounding/positive controls with complete
connected groups on actual JA90 input. Same frozen selection, actual
glossary/resource controls per pair, same admitted source and primary
MT, no full length inference. Existing freeze --explicit-only with
repeated --include, --baseline-sha256, --media-sha256, --presentation,
--plan, --context-max-bytes 160000 --evidence-budget 3
--visual-max-frames 6 --visual-thinking-budget 1024 (actual original
controls if different). Use --policy matched-baseline for BASE v22,
candidate for CAND v23, --expected-native-prompt-version with exact
policy, --request-audit, --source-root and --expected-commit. Read
actual --help and use prior accepted #41 command shape. No new harness.
One ordinary selected pair per recording. Evaluate naturally acquired
supplementary evidence and actual final choice; if no material acquisition
occurs report unexercised, do not force it or claim repair. No replay of
supplementary output exhaustion, no new provider diagnostics.
Execute these pairs when frozen comparison supports useful potential;
if decisive comparison fails or material control regression established,
skip expensive ordinary pairs and return all evidence. No extra tuning.

## 5. Conditional public qualification

If combined evidence supports material net benefit, perform one ordinary
current candidate public CLI on authenticated 90-second Japanese video
control, with admitted original native recording contract and actual
original resources/settings. Use prior #38 public CLI command shape:
    env PYTHONPATH=src:. "$PY" -m nvidia_transcribe.cli generate-subtitles "$MEDIA" --recording-contract "$REC" --output-dir "$PUBLIC_OUT" --model-resources "$RES" --source-quality auto --source-language ja --target-language en --translator riva --translation-review balanced --review-evidence auto --formats srt,ass --audio-stream "$STREAM"
Preserve actual source/primary/selected distinctions, no incompatible
review cache reuse. Inspect full actual request/schema/response and
selection, source fidelity, final cue lineage, costs, control meanings.
Require restored prohibition on ordinary path; no repeat for favorable
stochastic result. One compatible completed continuation if supported
without rewriting identity/path; one offline public CLI rerender with
identical SRT/ASS bytes, lineage, presentation, immutable render inputs,
actual stage/network receipts. No fresh full-length AWE/HOB ASR/MT.
If favorable and necessary to exercise materially changed supplementary
path, one ordinary bounded retained AWE excerpt public CLI is authorized
using supported native admission, normal acquisition, no forced caption.
No owner deploy or Studio restart. If ineffective/inconclusive stop;
no new prompt variants. Central adjudicates promotion or residual.
Final merged deployment and #36 gate disposition separate.

## 6. Return once

Private permission-0600 archive, unique safe relative regular paths,
manifest payload size/hash and complete SHA256SUMS verified. Include
exact refs/tree/blob/complete diff, frozen plan and all receipts,
actual response/decision projections plus decisive source evidence,
paired outcome matrix and denominators, control/atomic ownership,
original and actual selected evidence, completion/cost/recovery,
ordinary public/continuation/offline if executed, raw tests and
preservation/managed resource receipts. Keep full private checkpoints
host-side with exact hashes; omit original media/weights/credentials.
No private dialogue on GitHub. Return operator attachment.
RESULT=PASS_FOR_CENTRAL_ADJUDICATION|CANDIDATE_NOT_PROMISING|PARTIAL|BLOCKED|STALE
FROZEN_COMPARISON_BENEFIT, PROHIBITION_RESTORATION, CONTROL_REGRESSION,
SUPPLEMENTARY_RECONCILIATION, STRUCTURED_COMPLETION, ANCHOR_ADMISSION,
ATOMIC_OWNERSHIP, SOURCE_MT_OWNERSHIP, COST, DETERMINISTIC_VERIFY,
PUBLIC_WORKFLOW, CONTINUATION, OFFLINE_REPRODUCTION, PRESERVATION,
EXACT_TESTED_HEAD_SHA, EXACT_TESTED_TREE_SHA, REMOTE_BRANCH_HEAD_SHA,
DEPLOYED_MAIN_SHA, EVIDENCE_ARCHIVE_PATH, EVIDENCE_ARCHIVE_SIZE_BYTES,
EVIDENCE_ARCHIVE_SHA256; canonical COMMAND_SHAPE_FRICTION and
COMMANDS_MATCH_HANDOFF. Explicit unresolved limitations.
No remote update, PR, deployment, issue closure or whole-recording
repeat. Use Serena focused navigation, Probe supplemental, RTK for
routine filtering with raw exact evidence, OpenViking only bounded
historical context. Return one terminal packet, not intermediate handbacks.

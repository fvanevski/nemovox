# Issue #32 corrective qualification continuation

Predecessor: 89f9975953a13ac31d243822b40998767e979336.
Accepted partial handback archive SHA256:
6085b9a60ae118b992c6010f4c8bc69f17bfb3d00657f26e45aa0d0d03b41a71.
Main remains 89f888857c3374bec7d810c644c08a746980170b.

This document narrows the host execution scope of SOURCE_RECOVERY.md for the
corrective candidate. All original evidence, resource, isolation, source-only
and handback constraints still apply. Do not restart the completed campaign.

## Corrective implementation

Primary MOSS grammar is unchanged: empty lexical spans are rejected in the
primary recording path. Supplementary source-recovery and separation requests
explicitly use supplementary=True, with a distinct checkpoint key and native
header observation disposition. Structurally complete empty-text spans are
retained as nonlexical model observations with raw span, ordinal, speaker tag
and timing diagnostics. They are never dialogue or proof of silence. Raw event
ordinals survive mixed lexical/nonlexical output. If grammar is malformed or
unconsumed, no lexical fragment from that crop is admitted: the complete raw
generation and explicit rejected_grammar disposition are retained. A rejected
or empty observation is replayable without more inference at the same binding.
Infrastructure, resource, input/digest, invalid generation accounting and
device failures are hard failures, not ordinary no-speech evidence.
The subsequent qualification found exact generation exhaustion on one
supplementary crop. See SOURCE_RECOVERY_FINAL_QUALIFICATION.md for the
current rejected_capacity policy and remaining execution scope. Primary
capacity rejection is unchanged. Supplementary contracts cannot be used
as primary recording inputs.

Independent recognizer projection quarantines out-of-crop segments and
pathological exact repetition loops (eight identical consecutive segment
hypotheses, or long exact periodic strings); short legitimate repeats remain
eligible. Raw hypotheses are retained. These are conservative evidence gates,
not acoustic truth or a general disfluency removal policy.

Separation remains explicitly experimental. Gate low-energy stems before MOSS
using actual emitted PCM RMS <0.02 and RMS <0.15 of the stronger stream.
Whisper negative-control diagnostics are retained even for weak stems, but
excluded from usable stem observations. The thresholds are initial trial
choices, not calibrated speech/no-speech decisions. Flag time-overlapping
cross-stem lexical duplicates as possible bleed; never automatically admit
separated text or infer recording-wide identity from stream index. Strong
separated-stream recognition can still share hallucinations or suffer bleed.

## 1. Identity and deterministic checks

Authenticate the new target HEAD/tree from the Central kickoff and remote
issue/32/main refs. Use a clean isolated candidate worktree. Reauthenticate
the prior archive and existing private model resources; keep the predecessor
worktree, owner checkout, existing native recordings and live services intact.

Run the exact Section A commands in SOURCE_RECOVERY.md: focused, broader CPU
and Studio tests, py_compile of changed Python files, git diff --check. Retain
raw execution logs. The old 112/414/42 counts are prior-head receipts only.
New parameterized cases cover nonlexical/lexical mixtures, empty-only output,
malformed grammar, primary isolation, capacity failures, replay and corruption,
CPU receipt reuse, repetition and weak stems. Do not assume test counts until
actually collected.

## 2. Finish HOB and AWE configured production runs

Reuse the exact retained original media and native recording inputs. Do not
rerun full native ASR. Locate the prior real job output roots from the previous
commands/logs (not the archive's flattened copy layout). Use the same
output roots only after preserving the prior evidence and failed-run logs, or
make a private copy of those roots (keep native input paths and crop identity
stable where applicable). The corrective runtime selects a new content-bound
source-recovery namespace automatically. It may reuse earlier raw CPU worker
receipts from sibling namespaces only when the entire acquisition key,
actual input PCM hashes, checkpoint/worker identity, device and raw digest
match. Report actual reuse vs new inference. Never relabel a stale cache key,
delete checks or manufacture a successful manifest. The MOSS adapter and
supplementary key changed, so bounded MOSS crops require new acquisition; use
the existing managed worker, not old incomplete raw-only output. Native
recording contracts are retained inputs, not new same-version ASR checkpoints.

Run the same configured Riva/review-off command as before for both recordings.
Capture actual accepted source interpretation and all new/corrected IDs through
MT and ASS/SRT. The earlier pipeline stopped before any full-episode admission,
voice adjudication or translation; do not confuse candidate crop recognition
with an admitted correction. Include exact native/selected digest comparison,
every crop disposition and rejection, source-only positive and negative
adjudication, speaker target/anchor/decision evidence, timing and duplicate
assessment, deferred nominations, and emitted bytes. Preserve actual native
rows as private evidence. Compare scheduler coverage with the frozen case
matrix, including missed AWE positives; do not alter the scheduler using
evaluation references or force admission. If quality is insufficient, return
PARTIAL_QUALIFICATION with specific remaining class, not PASS by exception.

Same-version continuation: prove stable selected source digest, original
native identity, decisions, substantive translated rows and output bytes,
zero new inference for admitted caches. Report any differing canonical/translated
hashes with a field-level diff; do not assume runtime telemetry is the only
difference. Offline rerender without media must match both output formats.
Preserve earlier B1/B2 fallback evidence; perform a short current-head smoke
only as needed. Earlier B3 review-enabled excerpt succeeded but had zero
admitted source changes. For this continuation, use one short actual
source-only recording excerpt with an admitted changed-source case if feasible.
Alternatively run review on the actual interpreted full recording if the
bounded excerpt cannot reproduce the needed correction and doing so is
operationally reasonable; do not repeat both full reviews just to duplicate
#29. Verify current selected allocation and source/context cache binding.
If no real changed-source review test is feasible, report explicit gap.

## 3. Complete separation controls without repeating separator inference

The prior HOB positive two-case experiment already completed. Retain it;
do not run it again as a separate campaign. Finish the earlier four-case HOB
and AWE sets using the same frozen plans/case IDs and local CPU ClearVoice
environment. Use distinct new trial output roots and add:

    --reuse-separation-from "$PREDECESSOR_TRIAL_ROOT"

to the original Section C command with the new exact commit and output root.
The reuse path validates exact plan/media/recording/window/device/transform
identity, parent crop hashes, stem hashes and sample geometry before copying
only verified prior stem artifacts. It does not reuse old ASR contracts under
a different adapter/policy. Matching raw CPU challenger receipts can be reused
without rerunning Whisper. Do not change old trial markers, inputs, receipts or
stems. If exact retained stems are unavailable, perform only the missing
bounded separator acquisition. Keep CPU unless a concrete capacity blocker
requires the already authorized managed GPU path.

Expected deliverables: complete per-case mixed and separated recognition
diagnostics, low-energy abstentions, nonlexical/grammar dispositions,
repetition/overflow rejections, possible bleed flags, actual lexical recovery
and preservation assessments for both recordings, negative controls and
actual costs. No separation production admission in this candidate. If strong
overlap remains useful but asymmetric/negative cases are unreliable, recommend
selective future admission criteria with concrete evidence, not universal use.

## 4. Handback

Use one verified private evidence archive and direct handback per original
Section D. Include new exact head/tree and fresh remote refs, prior archive
digest, test/static logs, all actual source decisions and proof of their
downstream ownership, full new case receipts and raw selected generations,
prior-vs-current acquisition reuse, separate raw/rejected/projected evidence,
unchanged native identity, resume/rerender and review evidence, separation
controls, actual limitations and resource restoration. Preserve prior evidence
rather than re-archiving unrelated logs. No media, full PCM, weights, secrets,
full destination oracle or private artifacts on GitHub. No push, PR, merge,
deployment or issue mutation. Stop for Central adjudication.
